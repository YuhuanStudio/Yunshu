"""Leading instructions join the system prompt; later ones stay where the client put them."""
# ruff: noqa: F811

import pytest

from tests.support.anthropic_mid_system_support import _captured_messages, _engine  # noqa: F401,F811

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


@pytest.mark.parametrize("model", ["Qwen3.8-27B", "gemma-4-e4b"])
def test_trailing_system_note_stays_at_the_end(_engine, monkeypatch, model):
    engine, set_engine = _engine
    msgs = _captured_messages(engine, set_engine, monkeypatch, model, BODY)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "TOP_SYSTEM" in msgs[0]["content"] and "LEADING_NOTE" in msgs[0]["content"]
    assert "TURN_NOTE" not in msgs[0]["content"]
    assert (
        msgs[3]["content"] == "more\n\n<system-reminder>\nTURN_NOTE\n</system-reminder>"
    )


def test_changing_note_preserves_everything_before_it(_engine, monkeypatch):
    engine, set_engine = _engine
    a = dict(
        BODY, messages=BODY["messages"][:-1] + [{"role": "system", "content": "N1"}]
    )
    b = dict(
        BODY, messages=BODY["messages"][:-1] + [{"role": "system", "content": "N2"}]
    )
    ma = _captured_messages(engine, set_engine, monkeypatch, "Qwen3.8-27B", a)
    mb = _captured_messages(engine, set_engine, monkeypatch, "Qwen3.8-27B", b)
    assert ma[:-1] == mb[:-1]
    assert "N1" in ma[-1]["content"] and "N2" in mb[-1]["content"]
