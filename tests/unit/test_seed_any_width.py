"""Any integer seed is accepted, and the number the engine gets is one 64-bit value.

The sampler draws from a key built from the seed, and MLX's key takes 64 bits, so a seed wider than
that used to be refused at the door (``seed: must fit within signed 64-bit integer range``) on two
dialects and passed straight through on the rest, where it raised inside the generation step instead.
Every dialect now folds the seed the same way — the low 64 bits — so a caller may send any integer and
two spellings of one value (``7``, ``2**64 + 7``, ``-(2**64) + 7``) ask for the same reply.

Every row goes through the real app with a scripted engine; the seed is read back off the keyword set
the engine was called with.
"""

from __future__ import annotations

import pytest

from tests.support.wire_harness import Script, install

_MSGS = [{"role": "user", "content": "hi"}]

_MASK64 = 0xFFFFFFFFFFFFFFFF

# widths a caller can send: past 64 bits, negative past -2**63, and the edges themselves
SEEDS = (
    2**200,
    -(2**200),
    2**64,
    -(2**64),
    2**63,
    -(2**63) - 1,
    _MASK64,
    0,
    7,
)

DIALECTS = (
    ("openai-chat", "/v1/chat/completions"),
    ("openai-completions", "/v1/completions"),
    ("responses", "/v1/responses"),
    ("anthropic", "/v1/messages"),
    ("ollama-chat", "/api/chat"),
    ("ollama-generate", "/api/generate"),
    ("gemini", "/v1beta/models/scripted:generateContent"),
)


def _body(path: str, seed: object) -> dict:
    if path == "/v1/chat/completions":
        return {"model": "scripted", "messages": _MSGS, "seed": seed}
    if path == "/v1/completions":
        return {"model": "scripted", "prompt": "hi", "seed": seed}
    if path == "/v1/responses":
        return {"model": "scripted", "input": "hi", "seed": seed}
    if path == "/v1/messages":
        return {"model": "scripted", "max_tokens": 8, "messages": _MSGS, "seed": seed}
    if path.startswith("/api/"):
        base: dict = {"model": "scripted", "options": {"seed": seed}}
        if path == "/api/chat":
            base["messages"] = _MSGS
        else:
            base["prompt"] = "hi"
        return base
    return {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "generationConfig": {"seed": seed},
    }


@pytest.mark.parametrize("path", [d[1] for d in DIALECTS], ids=[d[0] for d in DIALECTS])
@pytest.mark.parametrize("seed", SEEDS)
def test_a_dialect_accepts_any_integer_seed_and_folds_it(
    monkeypatch, path: str, seed: int
) -> None:
    client, engine = install(monkeypatch, Script())
    resp = client.post(path, json=_body(path, seed))
    assert resp.status_code == 200, (
        f"seed={seed} -> {resp.status_code}: {resp.text[:200]}"
    )
    assert len(engine.calls) == 1, engine.calls
    assert engine.calls[0]["seed"] == seed & _MASK64, engine.calls[0]["seed"]


@pytest.mark.parametrize("seed", (2**200, -(2**200), 2**64 + 7, -(2**64) + 7))
def test_mcp_generate_accepts_any_integer_seed_and_folds_it(
    monkeypatch, seed: int
) -> None:
    client, engine = install(monkeypatch, Script())
    resp = client.post(
        "/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "generate",
                "arguments": {"messages": _MSGS, "seed": seed},
            },
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "error" not in body, body
    assert body["result"]["isError"] is False, body
    assert len(engine.calls) == 1, engine.calls
    assert engine.calls[0]["seed"] == seed & _MASK64, engine.calls[0]["seed"]


@pytest.mark.parametrize("seed", (7, 2**64 + 7, -(2**64) + 7))
def test_two_spellings_of_one_seed_ask_for_the_same_number(
    monkeypatch, seed: int
) -> None:
    """The fold is a function of the value, not of the width: these three are one seed."""
    client, engine = install(monkeypatch, Script())
    resp = client.post("/v1/chat/completions", json=_body("/v1/chat/completions", seed))
    assert resp.status_code == 200, resp.text[:200]
    assert engine.calls[0]["seed"] == 7, engine.calls[0]["seed"]


def test_every_choice_of_one_request_folds_its_own_seed(monkeypatch) -> None:
    """``n > 1`` derives a per-choice seed (``seed + index``) after the request parsed; that one folds too."""
    client, engine = install(monkeypatch, Script())
    resp = client.post(
        "/v1/responses",
        json={"model": "scripted", "input": "hi", "seed": 2**200, "n": 3},
    )
    assert resp.status_code == 200, resp.text[:200]
    assert engine.calls, engine.calls
    seen = [c["seed"] for c in engine.calls]
    assert seen, seen
    for got in seen:
        assert got is not None and 0 <= got <= _MASK64, seen
