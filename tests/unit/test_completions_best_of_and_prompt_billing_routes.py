"""/v1/completions through the real route with a stub engine (CPU only).

- best_of + echo: candidates are ranked on the completion's logprobs only. The echoed prompt's logprobs
  are the same for every candidate, so averaging them in dilutes longer completions and lets a worse, longer
  one win.
- multi-prompt billing: prompt_tokens counts each prompt that produced output once, keyed by the real prompt
  index, so a partial failure (a lost choice, a lost prompt) cannot skew the sum.
"""

from __future__ import annotations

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
