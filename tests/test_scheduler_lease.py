"""Single-instance scheduler lease: acquire, refuse, renew, take over, release."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from leo import db
from leo.config import Settings
from leo.events import EventBus
from leo.schedules.clock import FrozenClock
from leo.schedules.lease import (
    LEASE_KEY,
    SchedulerLease,
    SchedulerLeaseHeld,
)
from leo.tasks import DurableTaskEngine, Scheduler

START = datetime(2030, 1, 1, 9, 0, tzinfo=timezone.utc)


@pytest.fixture
async def env(tmp_path):
    db.set_db_path(tmp_path / "test.db")
    await db.initialize()
    clock = FrozenClock(START)
    settings = Settings()
    events = EventBus()
    engine = DurableTaskEngine(settings, events)
    return SimpleNamespace(
        settings=settings, events=events, engine=engine, clock=clock
    )


def _lease(clock: FrozenClock, owner: str, ttl: float = 30.0) -> SchedulerLease:
    return SchedulerLease(clock=clock, owner=owner, ttl_seconds=ttl)


async def test_acquire_writes_owner_and_expiry(env):
    lease = _lease(env.clock, "host-a:1:boot1")
    record = await lease.acquire()
    assert record.owner == "host-a:1:boot1"
    assert record.expires_at == START.timestamp() + 30.0

    stored = await lease.read()
    assert stored is not None and stored.owner == "host-a:1:boot1"

    status = await lease.status()
    assert status["held"] is True
    assert status["held_by_me"] is True
    assert status["stale"] is False


async def test_second_instance_is_refused(env):
    first = _lease(env.clock, "host-a:1:boot1")
    await first.acquire()

    second = _lease(env.clock, "host-b:2:boot2")
    with pytest.raises(SchedulerLeaseHeld) as excinfo:
        await second.acquire()
    assert "host-a:1:boot1" in str(excinfo.value)
    # The refusal must not have clobbered the holder's row.
    stored = await second.read()
    assert stored is not None and stored.owner == "host-a:1:boot1"


async def test_heartbeat_renewal_extends_expiry(env):
    lease = _lease(env.clock, "host-a:1:boot1")
    await lease.acquire()
    first_expiry = (await lease.read()).expires_at  # type: ignore[union-attr]

    env.clock.advance(seconds=20)
    assert await lease.renew() is True
    renewed = await lease.read()
    assert renewed is not None
    assert renewed.expires_at == env.clock.now().timestamp() + 30.0
    assert renewed.expires_at > first_expiry

    # A non-owner (or a released row) cannot renew someone else's lease.
    other = _lease(env.clock, "host-b:2:boot2")
    assert await other.renew() is False


async def test_stale_lease_is_taken_over_after_ttl(env):
    crashed = _lease(env.clock, "host-a:1:boot1")
    await crashed.acquire()  # ... then the process dies without releasing

    env.clock.advance(seconds=29)
    with pytest.raises(SchedulerLeaseHeld):
        await _lease(env.clock, "host-b:2:boot2").acquire()

    env.clock.advance(seconds=2)  # past the 30s TTL
    takeover = _lease(env.clock, "host-b:2:boot2")
    record = await takeover.acquire()
    assert record.owner == "host-b:2:boot2"
    stored = await takeover.read()
    assert stored is not None and stored.owner == "host-b:2:boot2"


async def test_release_frees_the_lease(env):
    lease = _lease(env.clock, "host-a:1:boot1")
    await lease.acquire()
    assert await lease.release() is True
    assert await lease.read() is None

    # Another instance may now acquire immediately, with no TTL wait.
    other = _lease(env.clock, "host-b:2:boot2")
    assert (await other.acquire()).owner == "host-b:2:boot2"


async def test_release_never_erases_a_takeover(env):
    old = _lease(env.clock, "host-a:1:boot1")
    await old.acquire()
    env.clock.advance(seconds=31)
    takeover = _lease(env.clock, "host-b:2:boot2")
    await takeover.acquire()

    # The old holder wakes up and tries to release: it no longer owns the row.
    assert await old.release() is False
    stored = await old.read()
    assert stored is not None and stored.owner == "host-b:2:boot2"

    # The old holder's stop must not disturb the takeover holder either.
    await old.stop()
    stored = await old.read()
    assert stored is not None and stored.owner == "host-b:2:boot2"
    assert await takeover.renew() is True


async def test_expired_owner_cannot_fire(env):
    lease = _lease(env.clock, "host-a:1:boot1")
    await lease.acquire()
    env.clock.advance(seconds=31)  # holder stalled past its TTL
    assert await lease.ensure_held() is False


async def test_no_double_fire_of_a_due_job(env):
    """One due job across a takeover: exactly one task is created."""
    first = Scheduler(
        env.engine, env.settings, env.events, clock=env.clock,
        lease=_lease(env.clock, "host-a:1:boot1"),
    )
    second = Scheduler(
        env.engine, env.settings, env.events, clock=env.clock,
        lease=_lease(env.clock, "host-b:2:boot2"),
    )
    await first.start_lease()
    # While the first holds the lease, the second cannot start at all.
    with pytest.raises(SchedulerLeaseHeld):
        await second.start_lease()

    await first.register_interval("ops", 60, "write report")
    await db.execute(
        "UPDATE schedules SET next_run_at=? WHERE name=?",
        (START.isoformat(), "ops"),
    )
    # The first scheduler stalls past its TTL: it no longer owns the lease,
    # so it must fire nothing even though the job is due.
    env.clock.advance(seconds=31)
    assert await first.tick(now=START + timedelta(seconds=31)) == []
    assert await db.fetchall("SELECT id FROM tasks") == []

    # The second takes over the stale lease and fires the due job exactly once.
    await second.start_lease()
    fired = await second.tick(now=START + timedelta(seconds=31))
    assert len(fired) == 1
    assert len(await db.fetchall("SELECT id FROM tasks")) == 1

    await first.stop_lease()
    await second.stop_lease()


async def test_lease_loser_does_not_drain_the_holders_tasks(env):
    """A lease loser must not dispatch or deliver the holder's work."""
    first = Scheduler(
        env.engine, env.settings, env.events, clock=env.clock,
        lease=_lease(env.clock, "host-a:1:boot1"),
    )
    second = Scheduler(
        env.engine, env.settings, env.events, clock=env.clock,
        lease=_lease(env.clock, "host-b:2:boot2"),
    )
    await first.start_lease()
    # The second was refused the lease, yet its loop still calls drain().
    with pytest.raises(SchedulerLeaseHeld):
        await second.start_lease()
    second._lease_started = True  # simulate a loop that outlived a lost lease

    calls: list[str] = []

    async def dispatch_ready(limit=None):
        calls.append("dispatch")
        return {"dispatched": []}

    async def deliver_terminal(limit=None):
        calls.append("delivery")
        return {"delivered": []}

    env.engine.dispatch_ready = dispatch_ready  # type: ignore[attr-defined]
    env.engine.deliver_terminal = deliver_terminal  # type: ignore[attr-defined]

    outcome = await second.drain()
    assert calls == []  # neither dispatch nor delivery ran for a loser
    assert outcome["dispatch"] is None
    assert outcome["delivery"] is None

    # The holder, in contrast, drains normally.
    holder = await first.drain()
    assert calls == ["dispatch", "delivery"]
    assert holder["dispatch"] == {"dispatched": []}

    await first.stop_lease()


async def test_tick_after_lease_loss_fires_nothing(env):
    scheduler = Scheduler(
        env.engine, env.settings, env.events, clock=env.clock,
        lease=_lease(env.clock, "host-a:1:boot1"),
    )
    await scheduler.start_lease()
    await scheduler.register_interval("ops", 60, "write report")
    await db.execute(
        "UPDATE schedules SET next_run_at=? WHERE name=?",
        (START.isoformat(), "ops"),
    )
    # Simulate a long stall: the lease expired under this instance.
    env.clock.advance(seconds=31)
    assert await scheduler.tick(now=START + timedelta(seconds=31)) == []
    assert await db.fetchall("SELECT id FROM tasks") == []
    await scheduler.stop_lease()


async def test_ensure_held_renews_only_when_the_lease_is_getting_old(env):
    lease = _lease(env.clock, "host-a:1:boot1")
    await lease.acquire()
    expiry = (await lease.read()).expires_at  # type: ignore[union-attr]

    # A fresh lease is checked, not rewritten: expiry is untouched.
    env.clock.advance(seconds=5)
    assert await lease.ensure_held() is True
    assert (await lease.read()).expires_at == expiry  # type: ignore[union-attr]

    # Past half the TTL it renews, so the expiry moves forward.
    env.clock.advance(seconds=11)  # 16s elapsed, 14s left of 30
    assert await lease.ensure_held() is True
    assert (await lease.read()).expires_at > expiry  # type: ignore[union-attr]


async def test_absurd_future_expiry_is_not_honoured(env):
    """A clock jump must not lock scheduling out for ages."""
    lease = _lease(env.clock, "host-a:1:boot1")
    await lease.acquire()
    far = START.timestamp() + 7200.0  # two hours out: beyond the 1h sanity cap
    await db.execute(
        "UPDATE kv SET value=json_set(value,'$.expires_at',?) WHERE key=?",
        (far, LEASE_KEY),
    )
    takeover = _lease(env.clock, "host-b:2:boot2")
    record = await takeover.acquire()  # not refused
    assert record.owner == "host-b:2:boot2"

    # A plausible lease (within the cap) is still refused normally.
    env.clock.advance(seconds=7200)
    await lease.acquire()
    with pytest.raises(SchedulerLeaseHeld):
        await _lease(env.clock, "host-c:3:boot3").acquire()


async def test_status_reports_stale_lease(env):
    lease = _lease(env.clock, "host-a:1:boot1")
    await lease.acquire()
    env.clock.advance(seconds=31)
    status = await lease.status()
    assert status["held"] is False
    assert status["stale"] is True
    assert status["owner"] == "host-a:1:boot1"


async def test_lease_row_lives_in_kv(env):
    await _lease(env.clock, "host-a:1:boot1").acquire()
    row = await db.fetchone("SELECT value FROM kv WHERE key=?", (LEASE_KEY,))
    assert row is not None


async def test_app_takes_over_after_crashed_holder_expires(env, monkeypatch):
    from unittest.mock import AsyncMock

    from leo.core.app import LeoApp

    holder = _lease(env.clock, "crashed")
    await holder.acquire()  # No heartbeat after a crash.
    app = LeoApp(env.settings)
    await app.initialize()
    app.scheduler.lease = _lease(env.clock, "replacement")
    monkeypatch.setattr(SchedulerLease, "heartbeat_interval", property(lambda _: 0.01))
    retried = asyncio.Event()
    ticking = asyncio.Event()
    start_lease = app.scheduler.start_lease

    async def acquire():
        try:
            await start_lease()
        except SchedulerLeaseHeld:
            if app._scheduler_task is not None:
                retried.set()
            raise

    async def tick():
        ticking.set()
        await asyncio.Future()

    monkeypatch.setattr(app.scheduler, "start_lease", acquire)
    monkeypatch.setattr(app.scheduler, "tick", tick)
    notify = env.settings.security.notify
    notify.enabled, notify.channel, notify.target = True, "telegram", "operator"
    monkeypatch.delenv("LEO_NO_NOTIFY", raising=False)
    send = AsyncMock(return_value={"success": False})
    monkeypatch.setattr(app.gateway, "send", send)
    try:
        await app.start_background(inbound=False)
        standby = app._scheduler_task
        assert standby is not None
        assert app._gateway_task is not None
        assert app._outbox_sweep_task is not None
        await app.start_background(inbound=False)
        assert app._scheduler_task is standby
        await asyncio.wait_for(retried.wait(), timeout=2)
        assert not ticking.is_set()
        assert (await holder.status())["held_by_me"]

        env.clock.advance(seconds=31)
        await asyncio.wait_for(ticking.wait(), timeout=2)
        assert (await app.scheduler.lease.status())["held_by_me"]
        # A crashed holder's lease expires within the TTL; the wait is short
        # and self-heals, so no alarm goes out (issue #529).
        send.assert_not_awaited()
    finally:
        await app.shutdown()
    assert await holder.read() is None


async def test_standby_notice_waits_until_past_the_grace_window(env, monkeypatch):
    from unittest.mock import AsyncMock

    from leo.core.app import LeoApp

    holder = _lease(env.clock, "live-holder", ttl=300.0)
    await holder.acquire()
    app = LeoApp(env.settings)
    await app.initialize()
    app.scheduler.lease = _lease(env.clock, "replacement")
    monkeypatch.setattr(SchedulerLease, "heartbeat_interval", property(lambda _: 0.01))
    monkeypatch.setattr("leo.core.app.owner_process_alive", lambda owner: True)
    ticking = asyncio.Event()

    async def tick():
        ticking.set()
        await asyncio.Future()

    monkeypatch.setattr(app.scheduler, "tick", tick)
    notify = env.settings.security.notify
    notify.enabled, notify.channel, notify.target = True, "telegram", "operator"
    monkeypatch.delenv("LEO_NO_NOTIFY", raising=False)

    async def send(*args, **kwargs):
        return {"success": True, "delivered": True}

    send = AsyncMock(side_effect=send)
    monkeypatch.setattr(app.gateway, "send", send)

    async def settle(rounds: int = 20) -> None:
        for _ in range(rounds):
            await asyncio.sleep(0.01)

    try:
        await app.start_background(inbound=False)
        # Let the standby coroutine start so its grace window begins at t0.
        await asyncio.sleep(0.05)
        # 30 seconds in: still inside the grace window, nothing sent.
        env.clock.advance(seconds=31)
        await settle()
        assert send.await_count == 0

        # Past 60 seconds with a live holder: exactly one notice.
        env.clock.advance(seconds=31)
        await settle()
        assert send.await_count == 1
        assert send.await_args.args[:2] == ("telegram", "operator")
        assert "without scheduling" not in send.await_args.args[2]

        # Still waiting later: do not repeat the notice.
        env.clock.advance(seconds=30)
        await settle()
        assert send.await_count == 1

        # The holder's lease finally expires and we take over.
        env.clock.advance(seconds=300)
        await asyncio.wait_for(ticking.wait(), timeout=2)
        assert (await app.scheduler.lease.status())["held_by_me"]
    finally:
        await app.shutdown()


async def test_standby_notice_suppressed_for_dead_holder_past_grace(env, monkeypatch):
    from unittest.mock import AsyncMock

    from leo.core.app import LeoApp

    holder = _lease(env.clock, "dead-holder", ttl=300.0)
    await holder.acquire()
    app = LeoApp(env.settings)
    await app.initialize()
    app.scheduler.lease = _lease(env.clock, "replacement")
    monkeypatch.setattr(SchedulerLease, "heartbeat_interval", property(lambda _: 0.01))
    monkeypatch.setattr("leo.core.app.owner_process_alive", lambda owner: False)
    ticking = asyncio.Event()

    async def tick():
        ticking.set()
        await asyncio.Future()

    monkeypatch.setattr(app.scheduler, "tick", tick)
    notify = env.settings.security.notify
    notify.enabled, notify.channel, notify.target = True, "telegram", "operator"
    monkeypatch.delenv("LEO_NO_NOTIFY", raising=False)
    send = AsyncMock(return_value={"success": True, "delivered": True})
    monkeypatch.setattr(app.gateway, "send", send)

    async def settle(rounds: int = 20) -> None:
        for _ in range(rounds):
            await asyncio.sleep(0.01)

    try:
        await app.start_background(inbound=False)
        env.clock.advance(seconds=61)
        await settle()
        # The holder is gone: the lease will self-heal when its TTL runs out.
        assert send.await_count == 0
        env.clock.advance(seconds=300)
        await asyncio.wait_for(ticking.wait(), timeout=2)
        assert (await app.scheduler.lease.status())["held_by_me"]
    finally:
        await app.shutdown()


def test_owner_process_alive_judges_only_same_host_same_boot(monkeypatch):
    import os
    import socket

    from leo.schedules import lease as lease_mod

    host = socket.gethostname()
    boot = lease_mod._boot_id()
    assert lease_mod.owner_process_alive(f"{host}:{os.getpid()}:{boot}:abcd") is True
    # A different host or boot cannot be judged from here.
    assert lease_mod.owner_process_alive(f"other-host:{os.getpid()}:{boot}:abcd") is None
    assert lease_mod.owner_process_alive(f"{host}:{os.getpid()}:otherboot:abcd") is None
    # Malformed ids are not judged.
    assert lease_mod.owner_process_alive("crashed") is None
    assert lease_mod.owner_process_alive(f"{host}:notapid:{boot}:abcd") is None
    # A pid that is definitely gone reads as dead.
    monkeypatch.setattr(lease_mod.os, "kill", _raise_process_lookup_error)
    assert lease_mod.owner_process_alive(f"{host}:999999:{boot}:abcd") is False


def test_owner_process_alive_windows_never_calls_os_kill(monkeypatch):
    """On Windows os.kill(pid, 0) terminates the holder; probe safely instead."""
    import socket

    from leo.schedules import lease as lease_mod

    host = socket.gethostname()
    boot = lease_mod._boot_id()
    owner = f"{host}:999999:{boot}:abcd"

    def _forbidden_kill(pid, sig):  # pragma: no cover - must never run
        raise AssertionError("os.kill must not be called on Windows")

    monkeypatch.setattr(lease_mod.sys, "platform", "win32")
    monkeypatch.setattr(lease_mod.os, "kill", _forbidden_kill)
    for verdict in (True, False, None):
        monkeypatch.setattr(
            lease_mod, "_windows_pid_alive", lambda pid, v=verdict: v
        )
        assert lease_mod.owner_process_alive(owner) is verdict


def test_windows_pid_alive_probe_semantics(monkeypatch):
    """The Windows probe judges via OpenProcess/GetExitCodeProcess only."""
    import ctypes as real_ctypes
    import sys
    from types import SimpleNamespace

    from leo.schedules import lease as lease_mod

    class _FakeFunction:
        def __init__(self, func):
            self._func = func
            self.restype = None
            self.argtypes = None

        def __call__(self, *args):
            return self._func(*args)

    def run_probe(*, handle, last_error=0, exit_code=259, exit_ok=True):
        closed = []

        def open_process(access, inherit, pid):
            assert access == 0x1000  # PROCESS_QUERY_LIMITED_INFORMATION
            assert inherit is False
            assert pid == 4242
            return handle

        def get_exit_code(handle_arg, code_ptr):
            assert handle_arg == handle
            if exit_ok:
                pointer = real_ctypes.cast(
                    code_ptr, real_ctypes.POINTER(real_ctypes.c_ulong)
                )
                pointer.contents.value = exit_code
            return exit_ok

        kernel32 = SimpleNamespace(
            OpenProcess=_FakeFunction(open_process),
            GetExitCodeProcess=_FakeFunction(get_exit_code),
            CloseHandle=_FakeFunction(closed.append),
        )
        fake_ctypes = SimpleNamespace(
            WinDLL=lambda name, use_last_error=False: kernel32,
            c_void_p=real_ctypes.c_void_p,
            c_ulong=real_ctypes.c_ulong,
            c_int=real_ctypes.c_int,
            byref=real_ctypes.byref,
            get_last_error=lambda: last_error,
        )
        monkeypatch.setitem(sys.modules, "ctypes", fake_ctypes)
        result = lease_mod._windows_pid_alive(4242)
        return result, closed

    # STILL_ACTIVE reads as alive; any real exit code reads as gone.
    assert run_probe(handle=123, exit_code=259) == (True, [123])
    assert run_probe(handle=123, exit_code=0) == (False, [123])
    # No handle: invalid pid is gone, access denied exists, else unjudged.
    assert run_probe(handle=0, last_error=87) == (False, [])
    assert run_probe(handle=0, last_error=5) == (True, [])
    assert run_probe(handle=0, last_error=6) == (None, [])
    # A failed exit-code read is inconclusive, and the handle still closes.
    assert run_probe(handle=123, exit_ok=False) == (None, [123])

    # A broken probe is inconclusive, never an exception.
    def broken_windll(name, use_last_error=False):
        raise OSError("no kernel32")

    monkeypatch.setitem(
        sys.modules, "ctypes", SimpleNamespace(WinDLL=broken_windll)
    )
    assert lease_mod._windows_pid_alive(4242) is None


def _raise_process_lookup_error(pid, sig):  # pragma: no cover - helper
    raise ProcessLookupError


@pytest.mark.parametrize("strict", [False, True])
async def test_app_can_stop_while_another_scheduler_owns_the_lease(env, strict, monkeypatch):
    from leo.core.app import LeoApp

    holder = _lease(env.clock, "active")
    await holder.acquire()
    env.settings.automation.require_lease = strict
    app = LeoApp(env.settings)
    await app.initialize()
    app.scheduler.lease = _lease(env.clock, "standby")
    try:
        if strict:
            with pytest.raises(SchedulerLeaseHeld):
                await app.start_background(inbound=False)
            assert app._scheduler_task is None
        else:
            monkeypatch.setattr(SchedulerLease, "heartbeat_interval", property(lambda _: 0.01))
            await app.start_background(inbound=False)
            standby = app._scheduler_task
            assert standby is not None
            attempted = asyncio.Event()

            async def busy():
                attempted.set()
                raise OSError("database busy")

            monkeypatch.setattr(app.scheduler, "start_lease", busy)
            await asyncio.wait_for(attempted.wait(), timeout=2)
            assert not standby.done()
    finally:
        await app.shutdown()
    if not strict:
        assert standby.cancelled()
    assert (await holder.status())["held_by_me"]
