"""A declared kernel fallback (ragged_attention_dtype: the MTP head's fp16 / fp32 attention runs masked SDPA, identical output) is not a smoke failure
against a base that predates the counting; any other new fallback still is."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_verify import abstages


def _smoke(base, cand):
    me = SimpleNamespace(
        hard=lambda *a, **k: ([], []),
        arm_fallbacks=lambda arm: cand if arm == "cand" else base,
        arm_declares_layers=lambda arm: True,
        a=SimpleNamespace(),
        arm_mode=lambda arm: (None, None),
        stage_result=lambda name, fail, infra, nums: {"fail": fail, **nums},
    )
    stage = next(
        c
        for c in vars(abstages).values()
        if isinstance(c, type) and hasattr(c, "stage_smoke")
    )
    return stage.stage_smoke(me)


def test_a_declared_fallback_is_noted_not_failed():
    out = _smoke([], ["ragged_attention_dtype"])
    assert out["declared_fallbacks"]["ragged_attention_dtype"]


def test_an_undeclared_new_fallback_still_fails():
    out = _smoke([], ["ragged_attention_dtype", "some_other_fallback"])
    assert any("some_other_fallback" in f for f in out["fail"])
    assert "ragged_attention_dtype" not in str(out["fail"])
