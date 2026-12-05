"""seeded_cold_equals_warm: a seeded sampled request equals itself from the prefix cache and cold again (VERIFY2 F22)."""

from __future__ import annotations

import pytest

from yunshu_verify.executors import _wire as w
from yunshu_verify.executors import identity
from yunshu_verify.executors.identity import Fail
from yunshu_verify.spec import Cell


class Engine:
    """Sampling keyed by seed; a hit is served from a stored prefix. ``drift`` makes a cache hit sample differently (the bug class)."""

    def __init__(self, claims=True, hits=True, drift=False, seed_blind=False):
        self.stored, self.claims, self.hits, self.drift, self.seed_blind, self.sent = (
            set(),
            claims,
            hits,
            drift,
            seed_blind,
            [],
        )

    def chat(self, ctx, body):
        self.sent.append(body)
        text = body["messages"][0]["content"]
        # the shared prefix: another question is a partial hit
        key = text.split("Question")[0]
        hit = key in self.stored and self.hits
        self.stored.add(key)
        seed = 0 if self.seed_blind else body["seed"]
        tok = f"s{seed}{'x' if hit and self.drift else ''}{'B' if text.endswith('shelf 40.') else ''}"
        return w.Gen(
            tokens=[tok],
            content=tok,
            logprobs=[-0.5],
            usage={"prompt_tokens_details": {"cached_tokens": 3000 if hit else 0}},
        )

    def clear(self, ctx, tries=5):
        self.stored.clear()
        return True


def run(monkeypatch, eng):
    monkeypatch.setattr(identity.w, "chat", eng.chat)
    monkeypatch.setattr(
        identity.w, "messages", lambda p: [{"role": "user", "content": p}]
    )
    monkeypatch.setattr(identity, "clear_all_tiers", eng.clear)
    monkeypatch.setattr(
        identity.w,
        "card",
        lambda ctx: {"yunshu": {"prefix_cache": {"supported": eng.claims}}},
    )
    monkeypatch.setattr(identity.w, "thinking_off", lambda c: {})

    class Ctx:
        vars = {"nonce": "n1"}

    cell = Cell(
        id="c",
        covers=(),
        level="L1",
        kind="identity",
        params={"mode": "apc_seeded", "seed": 7, "temperature": 1.0},
    )
    return identity._apc_seeded(cell, Ctx())


def test_a_seeded_hit_and_a_second_cold_equal_the_first_cold(monkeypatch):
    eng = Engine()
    out = run(monkeypatch, eng)
    assert (
        out.status == "PASS"
        and out.evidence["cached_tokens"] == {"repeat": 3000, "partial": 3000}
        and out.evidence["other_seed_differs"]
    )
    assert {b["seed"] for b in eng.sent} == {7, 8, 9, 10} and all(
        b["temperature"] == 1.0 for b in eng.sent
    )


def test_a_hit_that_samples_differently_fails(monkeypatch):
    with pytest.raises(Fail, match="seeded hit vs cold: tokens differ"):
        run(monkeypatch, Engine(drift=True))


def test_a_claimed_cache_that_never_hits_fails(monkeypatch):
    with pytest.raises(Fail, match="cached_tokens 0"):
        run(monkeypatch, Engine(hits=False))


def test_a_model_without_a_cache_or_with_blind_seeds_is_inconclusive(monkeypatch):
    out = run(monkeypatch, Engine(claims=False, hits=False))
    assert out.status == "INCONCLUSIVE" and "claims no prefix cache" in out.reasons[0]
    out = run(monkeypatch, Engine(seed_blind=True))
    assert (
        out.status == "INCONCLUSIVE" and "sampling was not exercised" in out.reasons[0]
    )
