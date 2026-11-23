"""apc_split_sweep: the table of where a partial prefix hit stops equalling a cold prefill (QK-norm dense layer, 11-23)."""

from __future__ import annotations

import pytest

from yunshu_verify.executors import _wire as w
from yunshu_verify.executors import identity
from yunshu_verify.executors.identity import Fail
from yunshu_verify.spec import Cell


def _cell(**p):
    return Cell(
        id="c",
        covers=(),
        level="L1",
        kind="identity",
        params={"mode": "apc_split", "prefix_facts": [60, 240], **p},
    )


class Server:
    """A fake engine: a request whose prefix was stored answers from a partial hit; ``bad_over`` facts makes that hit differ from cold."""

    def __init__(self, bad_over=None, restoring=False):
        self.stored, self.bad_over, self.restoring, self.n = (
            set(),
            bad_over,
            restoring,
            0,
        )

    def gen(self, ctx, prompt, mx, extra):
        facts_n = prompt.count("Fact ")
        key = prompt.split("\n")[0]
        hit = key in self.stored
        self.stored.add(key)
        differ = hit and self.bad_over is not None and facts_n > self.bad_over
        cached = 3040 if hit else (64 if self.restoring else 0)
        usage = {"prompt_tokens_details": {"cached_tokens": cached}}
        return w.Gen(
            tokens=["b" if differ else "a"],
            content="x",
            logprobs=[-0.3 if differ else -0.1],
            usage=usage,
        )

    def clear(self, ctx, tries=5):
        self.stored.clear()
        return True


def run(monkeypatch, server):
    monkeypatch.setattr(identity, "gen", server.gen)
    monkeypatch.setattr(identity, "clear_all_tiers", server.clear)
    monkeypatch.setattr(identity.w, "card", lambda ctx: {})
    monkeypatch.setattr(identity.w, "thinking_off", lambda c: {})

    class Ctx:
        vars = {"nonce": "n"}

    return identity._apc_split(_cell(), Ctx())


def test_an_engine_whose_partial_hits_equal_cold_passes(monkeypatch):
    out = run(monkeypatch, Server())
    assert out.status == "PASS" and [
        r["tokens_equal"] for r in out.evidence["rows"]
    ] == [True, True]


def test_the_failure_names_the_prefix_lengths_that_differ_and_their_restored_tokens(
    monkeypatch,
):
    with pytest.raises(
        Fail,
        match=r"240 facts \(restored 3040, logprob delta 0.2, tokens differ\) of 2 lengths",
    ) as e:
        run(monkeypatch, Server(bad_over=100))
    assert "60 facts" not in str(
        e.value
    )  # the short prefix is fine: the table localises the failure


def test_a_run_where_every_clear_left_a_restoring_tier_is_inconclusive_not_a_pass(
    monkeypatch,
):
    out = run(monkeypatch, Server(restoring=True))
    assert (
        out.status == "INCONCLUSIVE"
        and "cold reference" in out.reasons[0]
        or "partial hit" in out.reasons[0]
    )


def test_a_prefix_below_the_checkpoint_grid_restores_nothing_and_is_not_judged(
    monkeypatch,
):
    class Grid(Server):
        def gen(self, ctx, prompt, mx, extra):
            g = super().gen(ctx, prompt, mx, extra)
            if (
                prompt.count("Fact ") < 100
            ):  # too short for a checkpoint: nothing is ever restored
                g.usage = {"prompt_tokens_details": {"cached_tokens": 0}}
            return g

    out = run(monkeypatch, Grid())
    assert (
        out.status == "PASS"
        and out.evidence["rows"][0]["restored_tokens"] == 0
        and out.evidence["rows"][1]["restored_tokens"] == 3040
    )


def test_prior_requests_run_before_the_sweep(monkeypatch):
    server = Server()
    seen = []
    orig = server.gen
    monkeypatch.setattr(
        server,
        "gen",
        lambda ctx, prompt, mx, extra: (
            seen.append((prompt.split("]")[0], mx)) or orig(ctx, prompt, mx, extra)
        ),
    )
    monkeypatch.setattr(identity, "gen", server.gen)
    monkeypatch.setattr(identity, "clear_all_tiers", server.clear)
    monkeypatch.setattr(identity.w, "card", lambda ctx: {})
    monkeypatch.setattr(identity.w, "thinking_off", lambda c: {})

    class Ctx:
        vars = {"nonce": "n"}

    identity._apc_split(_cell(prior_requests=3, prior_tokens=128), Ctx())
    prior = [s for s in seen if "prior" in s[0]]
    assert (
        len(prior) == 3 and all(mx == 128 for _, mx in prior) and seen[:3] == prior
    )  # first, before any prefix is stored
