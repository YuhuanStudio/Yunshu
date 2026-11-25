"""scripts/research/model_family_check.py: the per-model judge fails closed (CPU only)."""

from tests.support.harness_path import use_harness

use_harness()

import model_family_check as mf  # noqa: E402


def _ok():
    return {n: {"status": "pass"} for n in mf.CELLS}


def test_all_pass():
    assert mf.judge(_ok()) == []


def test_missing_and_failed_cells_are_problems():
    cells = _ok()
    del cells["tools"]
    cells["chat"] = {"status": "fail", "detail": "empty"}
    assert mf.judge(cells) == ["chat: empty", "tools: missing"]


def test_untested_needs_a_reason_and_load_must_pass():
    cells = _ok()
    cells["vision"] = {"status": "untested"}
    assert mf.judge(cells) == ["vision: untested without a reason"]
    cells["vision"] = {"status": "untested", "detail": "text only"}
    assert mf.judge(cells) == []
    cells["load"] = {"status": "untested", "detail": "x"}
    assert mf.judge(cells) == ["load: did not pass"]


def test_content_and_reasoning_are_kept_apart():
    from types import SimpleNamespace

    msg = SimpleNamespace(content="Hello!", reasoning_content="1. The user asks")
    assert mf.message_fields(msg) == {
        "content": "Hello!",
        "reasoning_content": "1. The user asks",
    }


def test_reasoning_split_problems():
    good = {"content": "51", "reasoning_content": "17 times 3 is 51"}
    assert mf.reasoning_problem(good) is None
    assert "leaked" in mf.reasoning_problem(
        {"content": "</think>51", "reasoning_content": "x"}
    )
    assert "reasoning_content" in mf.reasoning_problem(
        {"content": "51", "reasoning_content": ""}
    )
    assert "final answer" in mf.reasoning_problem(
        {"content": " ", "reasoning_content": "x"}
    )
    assert mf.judge({**_ok(), "reasoning": {"status": "fail", "detail": "x"}}) == [
        "reasoning: x"
    ]


def test_timeout_flag_is_accepted_and_reaches_the_server_wait(monkeypatch, tmp_path):
    """MS-144 / G-02: the DeepSeek-V4 / GLM-5.3 family checks pass --timeout; the argparse rejected it (rc=2)."""
    import m3sweep_jobs

    seen = {}

    def boom(model, label, sets=(), online=False, token=None, timeout=None):
        seen["timeout"] = timeout
        raise RuntimeError("stop here")

    monkeypatch.setattr(m3sweep_jobs, "start_server", boom)
    out = tmp_path / "fam.json"
    mf.main(["--model", "/x/DSV4", "--out", str(out), "--timeout", "5400"])
    assert seen["timeout"] == 5400.0
