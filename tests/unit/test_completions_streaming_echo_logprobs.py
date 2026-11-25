"""(MED, stream↔non-stream parity): streaming echo+logprobs dropped ALL prompt-token
logprobs.

The non-streaming /v1/completions path prepends the prompt tokens' logprobs when echo=true
, but the streaming path emitted the echoed prompt as a bare text chunk with NO
logprobs and never requested prompt_logprobs — so an identical request returned prompt-token
logprobs non-streaming but not streaming. computes prompt_logprobs up front and emits
them in the echo chunk through the SAME shared helper (format_prompt_logprob_entries) the
non-streaming path uses, so the prepend + BOS-collapse logic can't drift between
the two paths.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from tests.support.completion_fold import fold_logprobs
from tests.support.wire_harness import Script, install
from yunshu_gateway.routers.completions import _open_completion_stream
from yunshu_gateway.wire.encoders.completions import (
    CompletionsEncoder,
    format_prompt_logprob_entries,
)
from yunshu_gateway.wire.events import Event
from yunshu_gateway.wire.parsers.completions import CompletionRequest, parse


class _Tok:
    _M = {1: "Hello", 2: " world", 3: "!", 10: "ok"}

    def decode(self, ids):
        return "".join(self._M.get(i, "") for i in ids)


_PROMPT = "Hello world!"  # Hello(5) " world"(6) "!"(1)


def test_helper_no_bos_first_token_null():
    # no-BOS (Qwen): prompt_logprobs=[None, e2, e3]; position 0 IS the first real token.
    pl = [None, {"token_id": 2, "logprob": -0.8}, {"token_id": 3, "logprob": -0.2}]
    out = format_prompt_logprob_entries(pl, _Tok(), 0, _PROMPT)
    assert [e["token"] for e in out] == ["Hello", " world", "!"]
    assert [e["logprob"] for e in out] == [None, -0.8, -0.2]


def test_helper_bos_collapses_phantom():
    # BOS (Llama/Gemma/Mistral): input_ids=[BOS,1,2,3] → prompt_logprobs has the BOS null slot
    # at index 0 and the first real token (id 1) carrying a logprob given BOS.
    pl = [
        None,
        {
            "token_id": 1,
            "logprob": -1.5,
        },  # first real token — must be nulled, no phantom
        {"token_id": 2, "logprob": -0.8},
        {"token_id": 3, "logprob": -0.2},
    ]
    out = format_prompt_logprob_entries(pl, _Tok(), 0, _PROMPT)
    assert [e["token"] for e in out] == ["Hello", " world", "!"]
    assert [e["logprob"] for e in out] == [None, -0.8, -0.2]
    assert "" not in [e["token"] for e in out]


def test_helper_empty_on_unusable_input():
    assert format_prompt_logprob_entries(None, _Tok(), 0, _PROMPT) == []
    assert format_prompt_logprob_entries([], _Tok(), 0, _PROMPT) == []
    assert format_prompt_logprob_entries("nope", _Tok(), 0, _PROMPT) == []
    # a single-token prompt ([None]) is valid: one entry covering the whole prompt, null logprob
    out = format_prompt_logprob_entries([None], _Tok(), 0, _PROMPT)
    assert out == [{"token": _PROMPT, "logprob": None, "top_logprobs": {}}]


def test_streaming_echo_chunk_carries_prompt_logprobs_from_the_first_output():
    pl = [None, {"token_id": 2, "logprob": -0.8}, {"token_id": 3, "logprob": -0.2}]
    enc = CompletionsEncoder(
        completion_id="c",
        model="m",
        prompt=_PROMPT,
        echo=True,
        logprobs=1,
        echo_prompt_logprobs=True,
        tokenizer=_Tok(),
    )
    assert enc.opening() == []  # the echo waits for the prompt logprobs
    (chunk,) = enc.feed(Event("start", output=SimpleNamespace(prompt_logprobs=pl)))
    ch = chunk["choices"][0]
    assert ch["text"] == _PROMPT
    assert ch["logprobs"]["tokens"] == ["Hello", " world", "!"]
    assert ch["logprobs"]["text_offset"] == [0, 5, 11]


def test_echo_without_logprobs_opens_with_the_bare_prompt():
    enc = CompletionsEncoder(completion_id="c", model="m", prompt="hi", echo=True)
    (chunk,) = enc.opening()
    assert chunk["choices"][0]["text"] == "hi"
    assert "logprobs" not in chunk["choices"][0]
    assert enc.feed(Event("start", output=SimpleNamespace(prompt_logprobs=None))) == []


def test_the_round_asks_the_engine_for_prompt_logprobs_when_echo_wants_them():
    seen = {}

    class _Eng:
        _tokenizer = None

        def generate_stream(self, **kw):
            seen.update(kw)

            async def _s():
                return
                yield

            return _s()

    req = CompletionRequest(
        model="m",
        prompt="abc",
        echo=True,
        logprobs=2,
        temperature=0,
        top_p=1,
        top_k=0,
        min_p=0,
        repetition_penalty=1,
        frequency_penalty=0,
        presence_penalty=0,
    )
    _open_completion_stream(
        _Eng(),
        "abc",
        req,
        parse(req),
        "cmpl-x",
        index=0,
        seed_index=0,
        cancel_event=None,
        lora_adapter=None,
    )
    assert seen["prompt_logprobs"] == 2


def test_nonstream_body_is_the_fold_of_the_same_echo_chunk():
    pl = [None, {"token_id": 2, "logprob": -0.8}, {"token_id": 3, "logprob": -0.2}]
    out = fold_logprobs({"prompt_logprobs": pl}, _Tok(), 0, echo=True, prompt=_PROMPT)
    assert out["tokens"][:3] == ["Hello", " world", "!"]


PL = [None, {"token_id": 2, "logprob": -0.8}, {"token_id": 3, "logprob": -0.2}]


def _serve(monkeypatch):
    """The scripted engine behind the real app, answering prompt_logprobs the way Engine does when asked."""
    client, eng = install(monkeypatch, Script(pieces=["ok"]))
    eng._tokenizer = _Tok()
    stream, whole = eng.generate_stream, eng.generate

    async def generate_stream(**kw):
        first = True
        async for o in stream(**kw):
            if first and kw.get("prompt_logprobs") is not None:
                o.prompt_logprobs = PL
            first = False
            yield o

    async def generate(**kw):
        out = await whole(**kw)
        if kw.get("logprobs") or kw.get("prompt_logprobs") is not None:
            out["prompt_logprobs"] = PL
            out["logprobs"] = [{"token_id": 10, "logprob": -0.3, "top_logprobs": []}]
        return out

    monkeypatch.setattr(eng, "generate_stream", generate_stream)
    monkeypatch.setattr(eng, "generate", generate)
    return client, eng


def _echo_logprobs(chunk):
    return chunk["choices"][0].get("logprobs")


def test_streaming_echo_chunk_carries_prompt_logprobs(monkeypatch):
    client, eng = _serve(monkeypatch)
    r = client.post(
        "/v1/completions",
        json={
            "model": "m",
            "prompt": _PROMPT,
            "stream": True,
            "echo": True,
            "logprobs": 1,
        },
    )
    objs = [json.loads(b[6:]) for b in r.text.split("\n\n") if b.startswith("data: {")]
    echo = objs[0]
    assert echo["choices"][0]["text"] == _PROMPT
    lp = _echo_logprobs(echo)
    assert lp["tokens"] == ["Hello", " world", "!"]
    assert lp["token_logprobs"] == [None, -0.8, -0.2]
    assert lp["text_offset"] == [0, 5, 11]
    # the engine was asked for them (logprobs=N is N prompt logprobs)
    assert eng.calls[-1]["prompt_logprobs"] == 1


def test_streaming_echo_without_logprobs_asks_for_none(monkeypatch):
    client, eng = _serve(monkeypatch)
    r = client.post(
        "/v1/completions",
        json={"model": "m", "prompt": _PROMPT, "stream": True, "echo": True},
    )
    objs = [json.loads(b[6:]) for b in r.text.split("\n\n") if b.startswith("data: {")]
    assert objs[0]["choices"][0]["text"] == _PROMPT
    assert not _echo_logprobs(objs[0])
    assert eng.calls[-1].get("prompt_logprobs") is None


def test_stream_and_non_stream_echo_logprobs_agree(monkeypatch):
    client, _ = _serve(monkeypatch)
    body = {"model": "m", "prompt": _PROMPT, "echo": True, "logprobs": 1}
    whole = client.post("/v1/completions", json=body).json()["choices"][0]["logprobs"]
    r = client.post("/v1/completions", json={**body, "stream": True})
    objs = [json.loads(b[6:]) for b in r.text.split("\n\n") if b.startswith("data: {")]
    streamed = _echo_logprobs(objs[0])
    n = len(streamed["tokens"])
    assert whole["tokens"][:n] == streamed["tokens"]
    assert whole["token_logprobs"][:n] == streamed["token_logprobs"]
    assert whole["text_offset"][:n] == streamed["text_offset"]
