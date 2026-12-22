"""The H44 GPU check fails for each condition it names (scripted server, no model)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).parents[2] / "scripts" / "research" / "compaction_tool_calls.py"
_spec = importlib.util.spec_from_file_location("compaction_tool_calls", _PATH)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def _model(compact_every=2, silent=False, answer=check.SECRET):
    """A scripted model: one call per turn, a compaction block every few turns, then ``answer``."""
    seen: list[dict] = []

    def post(body):
        seen.append(body)
        n = len(seen)
        asked = body["messages"][-1]["content"]
        if isinstance(asked, list) and any(
            b.get("text") == "Q?" for b in asked if isinstance(b, dict)
        ):
            return {"content": [{"type": "text", "text": answer}]}
        if silent:
            return {"content": [{"type": "text", "text": "I will read them."}]}
        use = {"type": "tool_use", "id": f"t{n}", "name": "read", "input": {}}
        block = (
            [{"type": "compaction", "content": "s"}]
            if "context_management" in body and n % compact_every == 0
            else []
        )
        return {"content": [*block, use]}

    return post, seen


def _run(post, trigger=None, turns=8, **kw):
    return check.run_loop(
        post,
        turns=turns,
        words=3,
        trigger=trigger,
        question="Q?",
        log=lambda _: 0,
        **kw,
    )


def test_a_working_run_passes_both_arms():
    plain = _run(_model()[0])
    compacted = _run(_model()[0], trigger=50000)
    assert check.check_plain(plain, 8) == []
    assert check.check_compacted(compacted, plain, 8) == []


def test_a_model_that_never_calls_stops_early_and_says_why():
    post, _ = _model(silent=True)
    plain = _run(post)
    assert plain["stopped_early_at"] == 1 and plain["plain_replies"][0]
    [why] = check.check_plain(plain, 8)
    assert "did not call the tool" in why


def test_each_failed_condition_has_its_own_reason():
    plain = _run(_model()[0])
    few = _run(_model(compact_every=100)[0], trigger=50000)
    forgot = _run(_model(answer="no idea")[0], trigger=50000)
    assert "compactions" in check.check_compacted(few, plain, 8)[0]
    assert "passphrase" in check.check_compacted(forgot, plain, 8)[0]
    written = {**forgot, "text_calls": 2, "answer": check.SECRET}
    assert "written-out" in check.check_compacted(written, plain, 8)[0]
    assert len(check.check_picture({"compactions": 1, "answer": "blue"})) == 2
    assert check.check_picture({"compactions": 2, "answer": "Red."}) == []


def test_the_task_carries_the_picture_and_the_secret_is_in_chapter_one():
    post, seen = _model()
    _run(post, picture=check.red_picture())
    assert seen[0]["messages"][0]["content"][0]["type"] == "image"
    assert seen[0]["temperature"] == 0 and "tool_choice" not in seen[0]
    assert check.SECRET in check.chapter(1, 3) and check.SECRET not in check.chapter(
        2, 3
    )


def test_ordinary_answers_are_not_calls():
    said = [{"type": "text", "text": "I will read the next chapter (2) now."}]
    assert not check.text_call(said)
    assert check.text_call([{"type": "text", "text": "Called read with {}."}])
