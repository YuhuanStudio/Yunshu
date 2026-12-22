"""Every LLM route charges the key's tokens_per_day with exactly what the engine reported: every
round of a server-tool request (not only the last), background runs, Gemini and Ollama."""

from __future__ import annotations

import asyncio

import pytest

from yunshu_engine import tool_format as tf
from yunshu_engine.request import RequestOutput
from yunshu_gateway.security import key_store
from yunshu_gateway.server_tools import search

from .faults.conftest import make_app  # noqa: F401
from .faults.harness import FakeEngine, asgi_call, running_app
from .test_server_loop_golden import FakeSearch

SEARCH = '<tool_call>{"name": "web_search", "arguments": {"query": "x"}}</tool_call>'


class _Metered(FakeEngine):
    """Round ``i`` asks for a search until ``rounds`` - 1, then answers; each round reports its own
    usage."""

    def __init__(self, rounds: int, *, hang: bool = False):
        super().__init__(model="m")
        self._yunshu_tool_formats = (tf.HERMES,)
        self.rounds = rounds
        self.hang = hang
        self.reported: list[tuple[int, int, int]] = []

    async def _run_inner(self, kwargs):
        i = len(self.reported)
        usage = (100 + i, 7 + i, 3 + i)
        self.reported.append(usage)
        out = dict(
            request_id="r",
            current_state="normal",
            error=None,
            prompt_tokens=usage[0],
            completion_tokens=usage[1],
            cached_tokens=usage[2],
        )
        text = SEARCH if i < self.rounds - 1 else "done"
        yield RequestOutput(new_text=text, finish_reason=None, finished=False, **out)
        while self.hang:
            cancel = kwargs.get("cancel_event")
            if cancel is not None and cancel.is_set():
                return
            await asyncio.sleep(0.005)
        yield RequestOutput(new_text="", finish_reason="stop", finished=True, **out)


MSG = [{"role": "user", "content": "hi"}]


def _chat(stream, search_on):
    extra = {"web_search_options": {}} if search_on else {}
    return "/v1/chat/completions", {
        "model": "m",
        "messages": MSG,
        "stream": stream,
        **extra,
    }


def _messages(stream, search_on):
    extra = (
        {"tools": [{"type": "web_search_20250305", "name": "web_search"}]}
        if search_on
        else {}
    )
    return "/v1/messages", {
        "model": "m",
        "max_tokens": 64,
        "messages": MSG,
        "stream": stream,
        **extra,
    }


def _responses(stream, search_on, **more):
    extra = {"tools": [{"type": "web_search"}]} if search_on else {}
    return "/v1/responses", {
        "model": "m",
        "input": "hi",
        "stream": stream,
        **extra,
        **more,
    }


def _background(stream, search_on):
    return _responses(stream, search_on, background=True, store=True)


def _gemini(stream, search_on):
    action = "streamGenerateContent" if stream else "generateContent"
    extra = {"tools": [{"googleSearch": {}}]} if search_on else {}
    return f"/v1beta/models/m:{action}", {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        **extra,
    }


def _ollama_chat(stream, _search):
    return "/api/chat", {"model": "m", "messages": MSG, "stream": stream}


def _ollama_generate(stream, _search):
    return "/api/generate", {"model": "m", "prompt": "hi", "stream": stream}


def _completions(stream, _search):
    return "/v1/completions", {"model": "m", "prompt": "hi", "stream": stream}


SEARCHING = [_chat, _messages, _responses, _background, _gemini]
ROUTES = [*SEARCHING, _ollama_chat, _ollama_generate, _completions]


@pytest.fixture
def key(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    store = key_store.configure(tmp_path / "keys.json")
    rec, secret = store.create("k", quotas={"tokens_per_day": 10**9})
    search.set_provider_for_tests(FakeSearch())
    yield store, rec, {"Authorization": f"Bearer {secret}"}
    search.set_provider_for_tests(None)
    key_store._store = None


def _charged(store, rec) -> tuple[int, int, int]:
    days = store.ledger._state[rec.id].days.values()
    return tuple(
        sum(d.get(k, 0) for d in days)
        for k in ("prompt_tokens", "completion_tokens", "cached_tokens")
    )


def _sum(reported):
    return tuple(map(sum, zip(*reported, strict=True)))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("route", "rounds"),
    [(r, 1) for r in ROUTES] + [(r, 3) for r in SEARCHING],
    ids=lambda v: getattr(v, "__name__", str(v)),
)
async def test_the_key_is_charged_what_the_engine_reported(
    make_app,  # noqa: F811
    key,
    route,
    rounds,
    stream,
):
    store, rec, headers = key
    eng = _Metered(rounds)
    app = make_app(eng)
    path, body = route(stream, rounds > 1)
    async with running_app(app):
        r = await asgi_call(app, "POST", path, body, headers=headers)
        assert r.status == 200, r.text
        for _ in range(400):
            if len(eng.reported) == rounds and _charged(store, rec) == _sum(
                eng.reported
            ):
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)  # a second charge would show by now
    assert len(eng.reported) == rounds
    assert _charged(store, rec) == _sum(eng.reported)


@pytest.mark.parametrize("route", [_chat, _messages, _responses, _ollama_chat])
async def test_a_client_that_leaves_is_charged_what_the_engine_had_reported(
    make_app,  # noqa: F811
    key,
    route,
):
    store, rec, headers = key
    eng = _Metered(1, hang=True)
    app = make_app(eng)
    path, body = route(True, False)
    async with running_app(app):
        await asgi_call(
            app, "POST", path, body, headers=headers, disconnect_after_s=0.5
        )
    assert _charged(store, rec) == _sum(eng.reported)
