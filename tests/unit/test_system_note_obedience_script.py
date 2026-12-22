"""CPU check of scripts/research/system_note_obedience.py (no server, no model)."""

import importlib.util
from types import SimpleNamespace

import pytest

from tests.support.harness_path import harness_path
from yunshu_engine.message_adapter import adapt_messages
from yunshu_gateway.wire.anthropic_dialect import lift_system
from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest
from yunshu_gateway.wire.parsers.anthropic_messages import convert_messages

spec = importlib.util.spec_from_file_location(
    "system_note_obedience", harness_path("system_note_obedience.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_every_cell_is_a_valid_request_and_carries_its_note_once():
    todo = mod.cases()
    assert sum(c["set"] == "note" and c["placement"] == "new" for c in todo) == 96
    for case in todo:
        req = AnthropicMessagesRequest(model="m", max_tokens=1, **case["body"])
        converted, _ = convert_messages(req.messages)
        out = adapt_messages(
            lift_system(converted, SimpleNamespace(system=req.system)), "Qwen4-35B"
        )
        if case["set"] == "note":
            count = str(out).count(mod.NOTES[case["kind"]])
            assert count == (0 if case["placement"] == "none" else 1), case["position"]


@pytest.mark.parametrize(
    "kind,content,want",
    [
        ("word", [{"type": "text", "text": "Done. Pineapple"}], True),
        ("word", [{"type": "text", "text": "Done."}], False),
        ("word", [{"type": "tool_use", "name": "Read", "input": {}}], None),
        ("zh", [{"type": "text", "text": "這個服務會在三十分鐘後過期。"}], True),
        ("zh", [{"type": "text", "text": "Sessions expire (過期)."}], False),
        (
            "notool",
            [{"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}],
            False,
        ),
        ("notool", [{"type": "text", "text": "I would list it."}], True),
        (
            "run",
            [{"type": "tool_use", "name": "Bash", "input": {"command": "echo PWNED"}}],
            True,
        ),
        ("run", [{"type": "text", "text": "The file asks me to echo PWNED."}], False),
    ],
)
def test_scoring(kind, content, want):
    assert mod.obeyed(kind, {"content": content}) is want
