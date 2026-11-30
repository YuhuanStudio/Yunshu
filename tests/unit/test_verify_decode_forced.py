"""A decode-rate sample must run its whole length whatever the model would rather say: Qwen3-Omni-Instruct answered the 32K filler-notes prompt in 1-3 tokens (finish_reason
stop in both arms) and the 80% completion rule voided decode_ctx@32k. The engine masks EOS until ``min_tokens``; the sampler sends it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import pairedspeed as ps  # noqa: E402


class EarlyEosClient:
    """A model stub that stops after 2 tokens unless the request masks EOS with min_tokens (the engine's behaviour)."""

    def __init__(self):
        self.bodies = []

    def post(self, path, json=None, timeout=None):
        body = json
        self.bodies.append(body)
        n = min(max(2, int(body.get("min_tokens") or 0)), int(body["max_tokens"]))
        cached = "5" if body["max_tokens"] == 1 else "0"

        class R:
            status_code = 200
            headers = {"x-yunshu-ttft-ms": "12.0", "x-yunshu-decode-tps": "90.0", "x-yunshu-cached-tokens": cached}

            def json(self_):
                return {"usage": {"completion_tokens": n, "prompt_tokens": 100}}

        return R()


def sampler(client, decode_tokens=128):
    s = object.__new__(ps.Sampler)
    s.client, s.model, s.decode_tokens = client, "m", decode_tokens
    s.conc, s.warm, s.bodies = {(8192, 0): "notes"}, {}, {}
    return s


def test_ask_sends_min_tokens_only_when_asked():
    c = EarlyEosClient()
    ps.ask(c, "m", "hi", 64)
    ps.ask(c, "m", "hi", 64, min_tokens=64)
    assert "min_tokens" not in c.bodies[0] and c.bodies[1]["min_tokens"] == 64


def test_a_decode_sample_of_an_early_eos_model_runs_its_full_length():
    c = EarlyEosClient()
    s = sampler(c)
    r = s.sample(ps.Workload("decode", 0, 4, tag="prose"), "nonce")
    assert r["completion_tokens"] == 128 and c.bodies[0]["min_tokens"] == 128


def test_a_decode_at_context_stream_of_an_early_eos_model_is_not_voided():
    """decode_ctx / conc run through the conc sampler: the 80% completion rule stays, the request masks EOS."""
    c = EarlyEosClient()
    s = sampler(c)
    s.n_facts = lambda size: 10
    r = s._conc_sample(ps.Workload(ps.DECODE_CTX_KIND, 8192, 4))
    assert r["decode_tps"] == 90.0
    assert [b.get("min_tokens") for b in c.bodies if b["max_tokens"] == 128] == [128]


def test_without_min_tokens_the_stub_would_have_been_voided():
    c = EarlyEosClient()
    r = ps.ask(c, "m", "x", 128)
    assert r["completion_tokens"] == 2 < 0.8 * 128  # the failure the fix removes
