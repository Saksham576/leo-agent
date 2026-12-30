from pathlib import Path

WORKFLOW = (
    Path(__file__).resolve().parents[1]
    / ".github" / "workflows" / "contributor-welcome.yml"
).read_text(encoding="utf-8")


def test_first_merged_pr_gets_contributor_list_line():
    assert "mergedCount <= 1" in WORKFLOW
    assert "You are now in the contributors list for LEO." in WORKFLOW


def test_returning_contributor_gets_count_aware_message():
    assert "returningLines" in WORKFLOW
    assert "merged PR" in WORKFLOW
    # The contributor-list line must not be unconditional: it appears
    # exactly once, inside the first-merge branch.
    assert WORKFLOW.count("You are now in the contributors list") == 1


def test_merged_count_is_as_of_this_prs_merge_not_scan_time():
    # Count from the pulls list, not the search index (index lag can
    # miss a just-merged PR), and only merges at or before this PR's
    # merged_at, so two merges in one scan get distinct ordinals.
    assert "search.issuesAndPullRequests" not in WORKFLOW
    assert "mergedAtByAuthor" in WORKFLOW
    assert "t <= thisMerge" in WORKFLOW
