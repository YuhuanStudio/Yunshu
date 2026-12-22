"""The silence measurement asks all three streaming routes for a required file-writing call."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_every_route_asks_for_a_streamed_required_call():
    path = Path(__file__).resolve().parents[2] / "scripts/research/tool_silence.py"
    spec = importlib.util.spec_from_file_location("tool_silence", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    requests = list(mod.requests("m"))
    assert [r[0] for r in requests] == list(mod.MARKS)
    for _route, _path, body in requests:
        assert body["stream"] and body["tools"] and body["tool_choice"]
