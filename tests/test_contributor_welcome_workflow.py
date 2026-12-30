from pathlib import Path

WORKFLOW = (
    Path(__file__).resolve().parents[1]
    / ".github" / "workflows" / "contributor-welcome.yml"
).read_text(encoding="utf-8")


def test_first_merged_pr_gets_contributor_list_line():
    assert "mergedCount <= 1" in WORKFLOW
    assert "You are now in the contributors list for LEO." in WORKFLOW


def test_returning_contributor_gets_count_aware_message():
    assert "is:pr is:merged" in WORKFLOW
    assert "returningLines" in WORKFLOW
    assert "merged PR" in WORKFLOW
    # The contributor-list line must not be unconditional: it appears
    # exactly once, inside the first-merge branch.
    assert WORKFLOW.count("You are now in the contributors list") == 1
