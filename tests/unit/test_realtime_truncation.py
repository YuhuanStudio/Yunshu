"""A long voice session keeps answering: the oldest turns leave the prompt once it would not fit
the context window (``truncation``, on by default)."""

from __future__ import annotations

import pytest

from tests.support.realtime_audio_support import _make_session
from yunshu_gateway import streaming


def _history():
    out = [{"role": "system", "content": "rules"}]
    for n in range(20):
        out.append({"role": "user", "content": f"question {n} " + "word " * 40})
        out.append({"role": "assistant", "content": "answer " * 40})
    out.append({"role": "user", "content": "last question"})
    return out


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(streaming, "get_max_context_window", lambda *a, **k: 800)
    return _make_session()


def test_oldest_turns_leave_the_prompt(session):
    kept = session._fit_to_window(_history(), 200, None)
    assert kept[0] == {"role": "system", "content": "rules"}
    assert kept[1]["role"] == "user" and kept[-1]["content"] == "last question"
    assert 2 < len(kept) < 30


def test_retention_ratio_drops_more_at_once(session):
    plain = session._fit_to_window(_history(), 200, None)
    assert "error" not in session.session.update(
        {"truncation": {"type": "retention_ratio", "retention_ratio": 0.5}}
    )
    less = session._fit_to_window(_history(), 200, None)
    assert len(less) < len(plain)


def test_disabled_and_short_histories_are_left_alone(session):
    short = [{"role": "user", "content": "hi"}]
    assert session._fit_to_window(short, 200, None) == short
    session.session.update({"truncation": "disabled"})
    assert session._fit_to_window(_history(), 200, None) == _history()


@pytest.mark.parametrize("bad", ["none", {"type": "retention_ratio"}, 3])
def test_bad_truncation_is_refused(session, bad):
    assert session.session.update({"truncation": bad}) == []
    assert session.session.last_errors


def _long(extra):
    return [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "old " * 400},
        {"role": "assistant", "content": "answer " * 200},
        *extra,
    ]


def test_a_call_is_never_parted_from_its_result(session):
    call = {"id": "call_1", "type": "function", "function": {"name": "f"}}
    history = _long(
        [
            {"role": "user", "content": "run it " + "word " * 100},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "user", "content": "and hurry up " + "word " * 300},
            {"role": "tool", "tool_call_id": "call_1", "content": "done"},
        ]
    )
    kept = session._fit_to_window(history, 200, None)
    assert len(kept) < len(history)
    called = {c["id"] for m in kept for c in m.get("tool_calls") or []}
    assert all(m["tool_call_id"] in called for m in kept if m["role"] == "tool")


def test_system_messages_the_client_added_stay(session):
    note = {"role": "system", "content": "the client's note"}
    kept = session._fit_to_window(
        _long(
            [
                note,
                {"role": "user", "content": "x " * 900},
                {"role": "user", "content": "last"},
            ]
        ),
        200,
        None,
    )
    assert kept[0]["content"] == "rules" and note in kept
    assert kept[-1]["content"] == "last" and len(kept) < 6


def test_a_call_that_never_got_a_result_does_not_stop_the_cutting(session):
    call = {"id": "call_lost", "type": "function", "function": {"name": "f"}}
    history = [{"role": "assistant", "content": "", "tool_calls": [call]}, *_history()]
    history.insert(0, {"role": "user", "content": "start"})
    kept = session._fit_to_window(history, 200, None)
    assert len(kept) < 30 and kept[-1]["content"] == "last question"
