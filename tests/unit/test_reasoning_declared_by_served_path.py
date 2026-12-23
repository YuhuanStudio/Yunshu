"""An alias or ``org/name`` id reaches what the served checkpoint declared, and equal directory names stay apart."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine import reasoning_parser
from yunshu_gateway.realtime.session import RealtimeSession


def _family(path: str) -> str:
    return reasoning_parser.get_reasoning_parser(path).family_name()


def test_two_checkpoints_with_one_directory_name_keep_their_own_declaration(
    monkeypatch,
) -> None:
    monkeypatch.setattr(reasoning_parser, "_DECLARED", {})
    reasoning_parser.declare_reasoning_format("/a/model", "[THINK]", "mistral3")
    reasoning_parser.declare_reasoning_format(
        "/b/model", "<|START_THINKING|>", "cohere2"
    )
    assert (_family("/a/model"), _family("/b/model")) == ("mistral", "cohere")


def test_the_session_asks_by_the_served_engines_path(monkeypatch) -> None:
    monkeypatch.setattr(reasoning_parser, "_DECLARED", {})
    reasoning_parser.declare_reasoning_format("/m/weights-7", "[THINK]", "mistral3")
    served = SimpleNamespace(
        _resolve_engine=lambda: SimpleNamespace(_model_path="/m/weights-7")
    )
    asked = RealtimeSession._reasoning_model(served, "claude-sonnet-4-5")
    assert _family(asked) == "mistral"

    def gone():
        raise RuntimeError("no model loaded")

    lost = SimpleNamespace(_resolve_engine=gone)
    assert RealtimeSession._reasoning_model(lost, "org/name") == "org/name"
