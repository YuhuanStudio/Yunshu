"""The fused Flash-Next GDN verify is reached from both qwen4_exp layer loops.

A pack whose HyperConnection weights are not affine (TensorFold 2-bit) keeps the upstream layer
loop; the GDN hook used to live only in the fused-HC loop, so that pack never reached the plan."""

import pytest

from yunshu_engine.arch.qwen4.kernels import qwen4_gdn, tf_hc_forward
from yunshu_engine.blocks.gdn_window import GDNWindowRecurrence
from yunshu_engine.kernels.omlx_q4 import gdn_verify_fused

language = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")


def test_both_loops_reach_the_plan_and_the_fallback_is_the_parent(monkeypatch):
    cls = language.Qwen4ExpBatchInvariantForward
    parent = cls.__mro__[1]
    # an earlier test in this worker may have installed the always-on hook (xdist order varies run to run), through the cache-replay
    # block rather than tf_hc_forward's own install: start from the pristine class; monkeypatch puts the earlier state back afterwards
    for name in ("_gated_delta", "_gated_delta_rows"):
        if name in cls.__dict__:
            monkeypatch.delattr(cls, name)
    assert "_gated_delta" not in cls.__dict__
    calls = []
    monkeypatch.setattr(
        gdn_verify_fused, "apply_arrays_cache_replay_patch", lambda: True
    )

    def fused(verifier, layer, inputs, mask, cache, original):
        calls.append(layer)
        return original(verifier, layer, inputs, mask, cache)

    monkeypatch.setattr(qwen4_gdn, "gated_delta", fused)
    # Resolved per call: a later patch of the parent (the oMLX prework) is what a fallback runs.
    monkeypatch.setattr(parent, "_gated_delta", lambda self, *a: ("parent", a))
    monkeypatch.setitem(tf_hc_forward._STATE, "gdn_original", None)
    try:
        from yunshu_engine.arch.qwen4.kernels import tf_hc_forward as _tf
        from yunshu_engine.blocks.gdn_window import register_cache_replay

        register_cache_replay(_tf._point_gated_delta)
        from yunshu_engine.blocks.owned import instance_class

        verifier = cls()
        instance_class(verifier)
        assert GDNWindowRecurrence.install_cache_replay(verifier)
        assert GDNWindowRecurrence.install_cache_replay(verifier)  # idempotent
        assert verifier._gated_delta("L", "x", None, "c") == (
            "parent",
            ("L", "x", None, "c"),
        )
        assert calls == ["L"]
    finally:
        monkeypatch.setitem(tf_hc_forward._STATE, "installed", True)
        monkeypatch.setitem(tf_hc_forward._STATE, "original", cls._model)
        tf_hc_forward.uninstall()
    assert "_gated_delta" not in cls.__dict__
