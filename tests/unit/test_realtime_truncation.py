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
