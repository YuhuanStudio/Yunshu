"""CPU checks for the long-recall research scripts: the prompt depends on the nonce only, and the served judge reads the first line."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/research"))
sys.path.insert(0, str(Path(__file__).parents[2] / "python"))

import served_long_recall as srv  # noqa: E402
import stock_long_recall as slr  # noqa: E402


def test_the_nonce_changes_the_prompt_and_the_default_keeps_the_old_one():
    count = lambda p: len(p) // 4  # noqa: E731
    a = slr.size_to_budget(count, 4000, nonce="a")
    b = slr.size_to_budget(count, 4000, nonce="b")
    assert a[0] != b[0] and a[0].startswith("[session a]")
    assert slr.size_to_budget(count, 4000)[0].startswith("[session stock]")
    assert 0.97 * 4000 <= a[1] <= 4000


def test_judge_reads_the_first_line_number():
    shelf = 10
    want = slr.expected_volume(shelf)
    assert srv.judge(f"{want}\n1\n2", shelf)["ok"]
    assert not srv.judge("3181\n1", shelf)["ok"]
    assert srv.judge("none", shelf)["got"] is None


def test_needle_items_are_nonce_times_shelf_and_the_prompt_carries_the_nonce():
    import served_needle as sv
    import stock_needle as sn

    got = sv.items(2300, 4, "a,b")
    assert len(got) == 8 and got[0][0] == "a" and got[4][0] == "b"
    assert sn.prompt_for("BODY", 767, "a").startswith("[session a] BODY")
    assert sn.prompt_for("BODY", 767).startswith("[session stock] BODY")


def test_the_stock_script_takes_facts_and_nonces():
    a = slr.parser().parse_args(["m", "131072", "--facts", "5331", "--nonces", "a1,a2"])
    assert a.facts == 5331 and a.nonces == "a1,a2" and a.rungs == [131072]
