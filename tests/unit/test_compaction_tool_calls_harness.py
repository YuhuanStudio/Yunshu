"""The H44 GPU check counts what it says it counts (scripted server, no model)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).parents[2] / "scripts" / "research" / "compaction_tool_calls.py"
_spec = importlib.util.spec_from_file_location("compaction_tool_calls", _PATH)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def test_the_loop_counts_compactions_and_written_out_calls():
    seen = []

    def post(body):
        n = len(seen)
        seen.append("context_management" in body)
        if n == 1:
            return {"content": [{"type": "text", "text": 'read({"chapter": 2})'}]}
        use = {"type": "tool_use", "id": f"t{n}", "name": "read", "input": {}}
        return {"content": ([{"type": "compaction"}] if n else []) + [use]}

    out = check.run_loop(post, turns=4, words=5, compact=True, trigger=50000)
    assert out["tool_calls"] == 4 and out["text_calls"] == 1 and out["plain_turns"] == 1
    assert out["compactions"] == sum(1 for _ in seen) - 2
    assert all(seen)


def test_ordinary_answers_are_not_calls():
    said = [{"type": "text", "text": "I will read the next chapter (2) now."}]
    assert not check.text_call(said)
    assert check.text_call([{"type": "text", "text": "Called read with {}."}])


def test_more_written_out_calls_with_compaction_is_a_failure():
    assert check.verdict({"text_calls": 2}, {"text_calls": 0}) != 0
    assert check.verdict({"text_calls": 1}, {"text_calls": 1}) == 0
    assert check.verdict({"text_calls": 0}, {"text_calls": 3}) == 0
