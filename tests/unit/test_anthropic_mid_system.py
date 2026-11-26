"""Instruction priority is preserved by canonical system hoisting."""
# ruff: noqa: F811

from tests.support.anthropic_mid_system_support import _captured_messages, _engine  # noqa: F401,F811
from yunshu_engine.message_adapter import keeps_mid_conversation_system


def test_instruction_messages_are_hoisted_for_all_families():
    assert not keeps_mid_conversation_system("Qwen3.8-27B-oQ4e-mtp")
    assert not keeps_mid_conversation_system("qwen2.5-3b")
    assert not keeps_mid_conversation_system("gemma-4-e4b-it")
    assert not keeps_mid_conversation_system("claude-3")
    assert not keeps_mid_conversation_system(None)


BODY = {
    "model": "claude-x",
    "max_tokens": 10,
    "system": "TOP_SYSTEM",
    "messages": [
        {"role": "system", "content": "LEADING_NOTE"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "working"},
        {"role": "user", "content": "more"},
        {"role": "system", "content": "TURN_NOTE"},
    ],
}


def test_qwen_hoists_trailing_system_note(_engine, monkeypatch):
    engine, set_engine = _engine
    msgs = _captured_messages(engine, set_engine, monkeypatch, "Qwen3.8-27B", BODY)
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant", "user"]
    assert "TOP_SYSTEM" in msgs[0]["content"] and "LEADING_NOTE" in msgs[0]["content"]
    assert "TURN_NOTE" in msgs[0]["content"]


def test_other_families_still_hoist(_engine, monkeypatch):
    engine, set_engine = _engine
    msgs = _captured_messages(engine, set_engine, monkeypatch, "gemma-4-e4b", BODY)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "TURN_NOTE" in msgs[0]["content"]


def test_changing_note_preserves_conversation_turns(_engine, monkeypatch):
    engine, set_engine = _engine
    a = dict(
        BODY, messages=BODY["messages"][:-1] + [{"role": "system", "content": "N1"}]
    )
    b = dict(
        BODY, messages=BODY["messages"][:-1] + [{"role": "system", "content": "N2"}]
    )
    ma = _captured_messages(engine, set_engine, monkeypatch, "Qwen3.8-27B", a)
    mb = _captured_messages(engine, set_engine, monkeypatch, "Qwen3.8-27B", b)
    assert ma[1:] == mb[1:]
    assert "N1" in ma[0]["content"] and "N2" in mb[0]["content"]
