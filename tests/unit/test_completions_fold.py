"""/v1/completions non-stream body is the fold of the stream: best_of, multi-prompt, echo + logprobs,
per-choice isolation, billing of every generated candidate."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.engine_stub import loaded_engine, result
from tests.support.gateway_registry import registry
from yunshu_gateway import capability_gate
from yunshu_gateway.routers import completions


class _Tok:
    _M = {1: "a", 2: "b", 10: "X", 11: "Y"}

    def encode(self, text, *a, **k):
        return [1 for _ in text.split()] or [1]

    def decode(self, ids):
        return "".join(self._M.get(i, "?") for i in ids)


def _lp(*vals):
    return [{"token_id": 10, "logprob": v, "top_logprobs": []} for v in vals]


def _client(monkeypatch, replies):
    """``replies``: one entry per engine call, a result dict or an Exception."""
    eng = loaded_engine(tokenizer=_Tok())
    calls: list[dict] = []

    async def generate(**kw):
        calls.append(kw)
        r = replies[len(calls) - 1]
        if isinstance(r, Exception):
            raise r
        return r

    eng.generate = generate  # type: ignore[method-assign]
    monkeypatch.setattr(registry(), "engine", eng)
    monkeypatch.setattr(capability_gate, "enforce_completion", lambda _r, _: None)
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(completions.router, prefix="/v1")
    return TestClient(app), calls


def test_best_of_keeps_the_best_candidate_bills_all_and_strips_forced_logprobs(
    monkeypatch,
):
    client, calls = _client(
        monkeypatch,
        [
            result("weak", 3, 4, logprobs=_lp(-3.0, -3.0)),
            result("strong", 3, 5, logprobs=_lp(-0.1, -0.1)),
        ],
    )
    with client:
        r = client.post(
            "/v1/completions",
            json={"model": "m", "prompt": "hi", "best_of": 2, "max_tokens": 4},
        )
    body = r.json()
    assert r.status_code == 200, r.text
    assert [c["text"] for c in body["choices"]] == ["strong"]
    assert "logprobs" not in body["choices"][0]  # forced for ranking only
    assert all(c["logprobs"] is True for c in calls)
    assert body["usage"]["completion_tokens"] == 9  # every generated candidate
    assert body["usage"]["prompt_tokens"] == 3


def test_a_failed_choice_is_skipped_and_all_failed_answers_the_last_error(monkeypatch):
    client, _ = _client(monkeypatch, [RuntimeError("boom"), result("ok", 2, 1)])
    with client:
        r = client.post(
            "/v1/completions",
            json={"model": "m", "prompt": "hi", "n": 2, "max_tokens": 4},
        )
    assert r.status_code == 200
    assert [c["text"] for c in r.json()["choices"]] == ["ok"]

    client, _ = _client(monkeypatch, [ValueError("bad input"), ValueError("bad input")])
    with client:
        r = client.post(
            "/v1/completions",
            json={"model": "m", "prompt": "hi", "n": 2, "max_tokens": 4},
        )
    assert r.status_code == 400


def test_echo_with_logprobs_asks_for_prompt_logprobs_and_prepends_them(monkeypatch):
    pl = [None, {"token_id": 2, "logprob": -0.5}]
    client, calls = _client(
        monkeypatch,
        [result("X", 2, 1, logprobs=_lp(-0.3), prompt_logprobs=pl)],
    )
    with client:
        r = client.post(
            "/v1/completions",
            json={
                "model": "m",
                "prompt": "ab",
                "echo": True,
                "logprobs": 1,
                "max_tokens": 1,
            },
        )
    choice = r.json()["choices"][0]
    assert calls[0]["prompt_logprobs"] == 1
    assert choice["text"] == "abX"
    assert choice["logprobs"]["tokens"] == ["a", "b", "X"]
    assert choice["logprobs"]["text_offset"] == [0, 1, 2]
    assert "prompt_logprobs" not in choice  # the client did not ask for the field


def test_multi_prompt_orders_choices_by_prompt(monkeypatch):
    client, calls = _client(monkeypatch, [result("one", 3, 1), result("two", 4, 1)])
    with client:
        r = client.post(
            "/v1/completions",
            json={"model": "m", "prompt": ["p1", "p2"], "max_tokens": 4},
        )
    body = r.json()
    assert [c["index"] for c in body["choices"]] == [0, 1]
    assert [c["text"] for c in body["choices"]] == ["one", "two"]
    assert body["usage"]["prompt_tokens"] == 7


def test_best_of_with_several_prompts_is_refused(monkeypatch):
    client, _ = _client(monkeypatch, [])
    with client:
        r = client.post(
            "/v1/completions",
            json={"model": "m", "prompt": ["a", "b"], "best_of": 2, "max_tokens": 4},
        )
    assert r.status_code == 400


@pytest.mark.parametrize("n", [1, 3])
def test_every_choice_gets_its_own_seed_stream(monkeypatch, n):
    client, calls = _client(monkeypatch, [result("t", 1, 1)] * n)
    with client:
        client.post(
            "/v1/completions",
            json={"model": "m", "prompt": "hi", "n": n, "seed": 7, "max_tokens": 2},
        )
    assert len({c["seed"] for c in calls}) == n
