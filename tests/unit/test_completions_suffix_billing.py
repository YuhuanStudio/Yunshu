"""Completion suffix is model context, never generated output."""

import json

import pytest

from tests.support.wire_harness import Script, install


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (
            ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
            "<|fim_prefix|>hi<|fim_suffix|>tail<|fim_middle|>",
        ),
        (("<PRE>", "<SUF>", "<MID>"), "<PRE>hi<SUF>tail<MID>"),
        (
            ("<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"),
            "<｜fim▁begin｜>hi<｜fim▁hole｜>tail<｜fim▁end｜>",
        ),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_suffix_is_fim_context(monkeypatch, tokens, expected, stream):
    client, engine = install(
        monkeypatch, Script(pieces=["one", " two", " STOP", " three"])
    )
    engine._tokenizer.get_vocab = lambda: dict.fromkeys(tokens, 1)
    r = client.post(
        "/v1/completions",
        json={
            "model": "m",
            "prompt": "hi",
            "suffix": "tail",
            "stop": ["STOP"],
            "stream": stream,
            "echo": True,
        },
    )
    assert r.status_code == 200, r.text
    assert engine.calls[0]["prompt"] == expected
    if stream:
        frames = [
            json.loads(line[6:])
            for line in r.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        text = "".join(c["text"] for f in frames for c in f.get("choices", []))
    else:
        text = r.json()["choices"][0]["text"]
    assert text == "hione two "
    assert "tail" not in text


@pytest.mark.parametrize("max_tokens", [0, 5])
def test_suffix_rejected_without_fim_tokens(monkeypatch, max_tokens):
    client, _ = install(monkeypatch)
    r = client.post(
        "/v1/completions",
        json={"model": "m", "prompt": "hi", "suffix": "tail", "max_tokens": max_tokens},
    )
    assert r.status_code == 400
    assert "fill-in-the-middle" in r.text


def test_suffix_stop_billing_and_ollama_routing(monkeypatch):
    client, engine = install(
        monkeypatch, Script(pieces=["one", " two", " STOP", " three", " four"])
    )
    engine._tokenizer.get_vocab = lambda: {
        t: i
        for i, t in enumerate(("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"))
    }
    plain = client.post(
        "/v1/completions", json={"model": "m", "prompt": "hi", "stop": ["STOP"]}
    )
    with_suffix = client.post(
        "/v1/completions",
        json={"model": "m", "prompt": "hi", "suffix": "0123456789", "stop": ["STOP"]},
    )
    assert plain.status_code == with_suffix.status_code == 200
    assert (
        plain.json()["usage"]["completion_tokens"]
        == with_suffix.json()["usage"]["completion_tokens"]
    )
    response = client.post(
        "/api/generate",
        json={"model": "m", "prompt": "hi", "suffix": "tail", "stream": False},
    )
    assert response.status_code == 200, response.text
    assert (
        engine.calls[-1]["prompt"] == "<|fim_prefix|>hi<|fim_suffix|>tail<|fim_middle|>"
    )


def test_suffix_max_tokens_zero_counts_fim_context(monkeypatch):
    client, engine = install(monkeypatch)
    engine._tokenizer.get_vocab = lambda: {
        t: i for i, t in enumerate(("<PRE>", "<SUF>", "<MID>"))
    }
    engine._tokenizer.encode = lambda text: list(text)
    r = client.post(
        "/v1/completions",
        json={
            "model": "m",
            "prompt": "hi",
            "suffix": "tail",
            "max_tokens": 0,
            "echo": True,
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["usage"]["prompt_tokens"] == len("<PRE>hi<SUF>tail<MID>")
    assert r.json()["choices"][0]["text"] == "hi"


def test_ollama_empty_suffix_still_uses_fim(monkeypatch):
    client, engine = install(monkeypatch)
    engine._tokenizer.get_vocab = lambda: {
        t: i for i, t in enumerate(("<PRE>", "<SUF>", "<MID>"))
    }
    r = client.post(
        "/api/generate",
        json={"model": "m", "prompt": "hi", "suffix": "", "stream": False},
    )
    assert r.status_code == 200, r.text
    assert engine.calls[-1]["prompt"] == "<PRE>hi<SUF><MID>"
