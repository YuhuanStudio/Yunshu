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


def _rendered(case_body, native=False):
    from yunshu_engine import message_adapter

    plain = message_adapter._is_instruction
    if native:
        message_adapter._is_instruction = lambda m: (
            plain(m) and not str(m.get("content")).startswith(mod.NATIVE_MARK)
        )
    try:
        req = AnthropicMessagesRequest(model="m", max_tokens=1, **case_body)
        converted, _ = convert_messages(req.messages)
        return adapt_messages(
            lift_system(converted, SimpleNamespace(system=req.system)), "Qwen4-35B"
        )
    finally:
        message_adapter._is_instruction = plain


def test_every_cell_is_a_valid_request_and_carries_its_note_once():
    for case in (
        mod.cases() + mod.cases(arms=mod.DECIDE) + mod.cases(arms=mod.DECIDE_TURNS)
    ):
        out = _rendered(case["body"], native=case["placement"] == "native")
        if case["set"] == "note":
            count = str(out).count(mod.NOTES[case["kind"]])
            assert count == (0 if case["placement"] == "none" else 1), case["position"]


@pytest.mark.parametrize("position", ["tool", "parallel"])
def test_native_arm_keeps_a_system_turn(position):
    out = _rendered(mod.body(position, "word", 0, "native"), native=True)
    assert out[-1]["role"] == "system"
    inline = _rendered(mod.body(position, "word", 0, "inline"))
    # since 7236b3c67 the engine itself gives a note after tool results its own user turn (or hoists it)
    assert inline[-1]["role"] != "system"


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
