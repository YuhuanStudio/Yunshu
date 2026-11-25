"""Chat, Completions, Responses and Messages build their non-stream body by folding the same round the
stream runs (one output path): each router has a fold function over the encoder and none re-parses text."""

from __future__ import annotations

from pathlib import Path

ROUTERS = Path(__file__).resolve().parents[2] / "python" / "yunshu_gateway" / "routers"


def _src(name: str) -> str:
    return (ROUTERS / name).read_text()


def test_chat_non_stream_folds_the_round() -> None:
    s = _src("chat.py")
    assert "async def _fold_choice" in s and "await _fold_choice(" in s


def test_completions_non_stream_folds_the_round() -> None:
    s = _src("completions.py")
    assert "await _fold_completion(" in s


def test_responses_non_stream_folds_the_round() -> None:
    s = _src("responses.py")
    assert "await rd.fold_response_choice(" in s


def test_messages_non_stream_folds_the_round() -> None:
    s = _src("anthropic.py")
    assert "async def _fold()" in s
