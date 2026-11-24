"""Byte golden of the server-tool loops' streams (Anthropic Messages and Responses), recorded on the
code before the loops became a pipeline wrapper. The inner generation is scripted; ids and times are
normalised. Regenerate only on an intended wire change: YUNSHU_REGEN_STREAM_GOLDEN=1.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from tests.support.server_tools_helpers import FakeSearch, ScriptedInner, scripted_round
from tests.support.server_tools_responses_helpers import (
    ScriptedResponses,
    scripted_responses_round,
)
from tests.support.server_tools_responses_helpers import call as rcall
from tests.support.server_tools_responses_helpers import text as rtext
from yunshu_gateway.routers import anthropic, responses
from yunshu_gateway.server_tools import anthropic_loop, responses_loop, search

GOLDEN = Path(__file__).parent.parent / "fixtures" / "server_loop_golden.json"
_NORM = [
    (
        re.compile(r"(srvtoolu|toolu|msg|resp|ws|rs|fc|mcp|item)[-_][0-9A-Za-z]{6,}"),
        r"\1_ID",
    ),
    (re.compile(r'"(created_at|completed_at|ms)": ?[0-9.]+'), r'"\1": 0'),
]
WS_A = {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}


def _norm(raw: str) -> str:
    for rx, rep in _NORM:
        raw = rx.sub(rep, raw)
    return raw


def _anthropic_search(monkeypatch) -> str:
    search.set_provider_for_tests(FakeSearch())
    inner = ScriptedInner(
        [
            (
                [
                    {"type": "text", "text": "Let me look."},
                    {
                        "type": "tool_use",
                        "id": "toolu_model1",
                        "name": "web_search",
                        "input": {"query": "q"},
                    },
                ],
                "tool_use",
            ),
            ([{"type": "text", "text": "Result [2]."}], "end_turn"),
        ]
    )
    monkeypatch.setattr(anthropic_loop, "engine_round", scripted_round(inner))
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(anthropic.router, prefix="/v1")
    body = {
        "model": "m",
        "max_tokens": 256,
        "stream": True,
        "messages": [{"role": "user", "content": "find yunshu"}],
        "tools": [WS_A],
    }
    with TestClient(app).stream("POST", "/v1/messages", json=body) as r:
        return r.read().decode()


def _responses_search(monkeypatch) -> str:
    search.set_provider_for_tests(FakeSearch())
    inner = ScriptedResponses(
        [
            [rcall("web_search", {"query": "yunshu"})],
            [rtext("Yunshu is a local engine [1]. MLX too [2].")],
        ]
    )
    monkeypatch.setattr(responses_loop, "engine_round", scripted_responses_round(inner))
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(responses.router, prefix="/v1")
    body = {
        "model": "m",
        "input": "find yunshu",
        "tools": [{"type": "web_search"}],
        "store": False,
        "stream": True,
    }
    return TestClient(app).post("/v1/responses", json=body).text


SCENARIOS = {
    "anthropic/web_search_stream": _anthropic_search,
    "responses/web_search_stream": _responses_search,
}


@pytest.fixture(autouse=True)
def _provider():
    search.set_provider_for_tests(None)
    yield
    search.set_provider_for_tests(None)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_server_loop_stream_equals_golden(name, monkeypatch):
    got = _norm(SCENARIOS[name](monkeypatch))
    assert got.strip()
    if os.environ.get("YUNSHU_REGEN_STREAM_GOLDEN"):
        g = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
        g[name] = got
        print("GOLDEN-BEGIN", json.dumps({name: got}), "GOLDEN-END")
        GOLDEN.write_text(
            json.dumps(g, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
        )
    assert got == json.loads(GOLDEN.read_text())[name]
