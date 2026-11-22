"""The identity concurrent mode staggers arrivals and ramps lengths (rows join and leave a running decode)."""

import time

import pytest

from yunshu_verify.executors import _wire as w
from yunshu_verify.executors import identity
from yunshu_verify.spec import Cell


def _cell(**p):
    return Cell(
        id="c",
        covers=(),
        level="L1",
        kind="identity",
        params={"mode": "concurrent", **p},
    )


def test_validate_rejects_negative_stagger():
    with pytest.raises(ValueError):
        identity.validate(_cell(n=4, stagger_s=-1))
    identity.validate(_cell(n=4, stagger_s=0.2, ramp=8, span=900))


def test_requests_arrive_staggered_with_ramped_lengths(monkeypatch):
    seen = []

    def fake_gen(ctx, prompt, mx, extra):
        seen.append((time.monotonic(), len(prompt), mx))
        return w.Gen(tokens=["a"], content="a", logprobs=[0.0])

    monkeypatch.setattr(identity, "gen", fake_gen)
    monkeypatch.setattr(identity, "clear_all_tiers", lambda ctx: True)
    monkeypatch.setattr(identity.w, "card", lambda ctx: {})
    monkeypatch.setattr(identity.w, "thinking_off", lambda c: {})

    class Ctx:
        vars = {"nonce": "n"}

    identity._concurrent(
        _cell(n=3, max_tokens=10, ramp=5, span=500, stagger_s=0.2), Ctx()
    )
    conc = seen[3:]  # the first three are the solo pass
    assert sorted(m for _, _, m in conc) == [10, 15, 20]
    assert sorted(l for _, l, _ in conc)[0] < sorted(l for _, l, _ in conc)[-1]
    t = sorted(x[0] for x in conc)
    assert t[2] - t[0] >= 0.35
