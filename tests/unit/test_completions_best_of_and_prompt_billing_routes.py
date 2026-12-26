"""/v1/completions through the real route with a stub engine (CPU only).

- best_of + echo: candidates are ranked on the completion's logprobs only. The echoed prompt's logprobs
  are the same for every candidate, so averaging them in dilutes longer completions and lets a worse, longer
  one win.
- multi-prompt billing: prompt_tokens counts each prompt that produced output once, keyed by the real prompt
  index, so a partial failure (a lost choice, a lost prompt) cannot skew the sum.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from tests.support.engine_stub import chunk, loaded_engine, result
from tests.support.gateway_registry import set_engine
from yunshu_gateway.main import create_app


class _Tok:
    _M = {1: "b", 2: "c", 10: "X", 11: "Y"}

    def decode(self, ids):
        return "".join(self._M.get(i, "?") for i in ids)

    def encode(self, text, add_special_tokens=False):
        return text.split()


def _post(monkeypatch, generate, **body):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("m", tokenizer=_Tok())

    async def generate_stream(prompt=None, **kw):
        # the route folds the stream: script one final output carrying the whole reply
        res = await generate(prompt=prompt, **kw)
        yield chunk(
            text=res["text"],
            new_text=res["text"],
            prompt_tokens=res["prompt_tokens"],
            completion_tokens=res["completion_tokens"],
            finished=True,
            finish_reason="stop",
            logprobs=res["logprobs"],
            prompt_logprobs=res["prompt_logprobs"],
        )

    monkeypatch.setattr(engine, "generate_stream", generate_stream)
    set_engine(engine)
    try:
        return TestClient(create_app()).post(
            "/v1/completions", json={"model": "m", **body}
        )
    finally:
        set_engine(None)


def _lp(token_id, logprob):
    return {"token_id": token_id, "logprob": logprob, "top_logprobs": []}


def test_best_of_with_echo_ranks_on_the_completion_not_the_echoed_prompt(monkeypatch):
    # prompt "abc": its two scored tokens carry -8 each in every candidate.
    # call 1: six weak completion tokens (avg -3.0); call 2: one strong token (avg -0.1).
    # With the prompt averaged in, call 1 would win (-34/8 = -4.25 vs -16.1/3 = -5.4).
    prompt_lps = [None, _lp(1, -8.0), _lp(2, -8.0)]
    calls = []

    async def generate(prompt=None, **kw):
        calls.append(prompt)
        if len(calls) == 1:
            return result(
                "XXXXXX",
                prompt_tokens=3,
                completion_tokens=6,
                logprobs=[_lp(10, -3.0)] * 6,
                prompt_logprobs=prompt_lps,
            )
        return result(
            "Y",
            prompt_tokens=3,
            completion_tokens=1,
            logprobs=[_lp(11, -0.1)],
            prompt_logprobs=prompt_lps,
        )

    r = _post(
        monkeypatch, generate, prompt="abc", echo=True, n=1, best_of=2, logprobs=1
    )
    assert r.status_code == 200, r.text
    assert len(calls) == 2
    body = r.json()
    assert [c["text"] for c in body["choices"]] == ["abcY"]
    # the echoed prompt's tokens lead the returned logprobs; only the completion was ranked
    assert body["choices"][0]["logprobs"]["token_logprobs"] == [None, -8.0, -8.0, -0.1]
    assert (
        body["usage"]["completion_tokens"] == 7
    )  # every generated candidate is billed


def test_multi_prompt_prompt_tokens_survive_a_partial_failure(monkeypatch):
    # prompts a/b/c x n=2 (p=10/20/30): a's first choice fails, b fails twice; sum = a + c = 10 + 30
    seen: dict[str, int] = {}
    tokens = {"a": 10, "b": 20, "c": 30}

    async def generate(prompt=None, **kw):
        seen[prompt] = seen.get(prompt, 0) + 1
        if prompt == "b" or (prompt == "a" and seen[prompt] == 1):
            raise RuntimeError("choice failed")
        return result("x", prompt_tokens=tokens[prompt], completion_tokens=1)

    r = _post(monkeypatch, generate, prompt=["a", "b", "c"], n=2)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["choices"]) == 3
    assert body["usage"]["prompt_tokens"] == 40


@pytest.mark.parametrize("prompt", [[1, 2], [[1, 2], [2, 1]]])
@pytest.mark.parametrize("echo", [False, True])
def test_token_prompts_preserve_ids_and_echo_decoded_text(monkeypatch, prompt, echo):
    calls = []

    async def generate(prompt=None, **kw):
        calls.append((prompt, kw.get("raw_prompt_ids")))
        return result("X", prompt_tokens=2, completion_tokens=1)

    r = _post(monkeypatch, generate, prompt=prompt, echo=echo)
    assert r.status_code == 200, r.text
    ids = prompt if isinstance(prompt[0], list) else [prompt]
    assert [c[1] for c in calls] == ids
    texts = [_Tok().decode(p) for p in ids]
    assert [c["text"] for c in r.json()["choices"]] == [
        (t if echo else "") + "X" for t in texts
    ]


@pytest.mark.parametrize("prompt", [[1, 2], [[1, 2], [2, 1]]])
def test_streamed_token_prompts_echo_and_bill_each_prompt_once(monkeypatch, prompt):
    calls = []

    async def generate(prompt=None, **kw):
        calls.append(kw.get("raw_prompt_ids"))
        return result("X", prompt_tokens=2, completion_tokens=1)

    r = _post(
        monkeypatch,
        generate,
        prompt=prompt,
        echo=True,
        stream=True,
        n=2,
        stream_options={"include_usage": True},
    )
    assert r.status_code == 200, r.text
    frames = [
        json.loads(line[6:])
        for line in r.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    ids = prompt if isinstance(prompt[0], list) else [prompt]
    assert calls == [p for p in ids for _ in range(2)]
    texts = {}
    for f in frames:
        for c in f["choices"]:
            texts[c["index"]] = texts.get(c["index"], "") + c["text"]
    assert list(texts.values()) == [
        _Tok().decode(p) + "X" for p in ids for _ in range(2)
    ]
    assert frames[-1]["usage"]["prompt_tokens"] == 2 * len(ids)
    assert frames[-1]["usage"]["completion_tokens"] == 2 * len(ids)


@pytest.mark.parametrize("prompt", [[12], [[1], [12]]])
def test_out_of_vocabulary_prompt_ids_are_refused(monkeypatch, prompt):
    monkeypatch.setattr(_Tok, "vocab_size", 12, raising=False)

    async def generate(**kw):
        pytest.fail("invalid prompt must not reach inference")

    r = _post(monkeypatch, generate, prompt=prompt)
    assert r.status_code == 400 and "prompt" in r.text


def test_empty_nested_token_prompt_is_refused(monkeypatch):
    async def generate(**kw):
        pytest.fail("empty prompt must not reach inference")

    r = _post(monkeypatch, generate, prompt=[[1], []])
    assert r.status_code == 400 and "prompt" in r.text
