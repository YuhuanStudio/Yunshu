"""What the per-instance bindings of SPEC-170 must not change for those who hold the same objects."""

from __future__ import annotations

import asyncio
import gc
import weakref

import mlx.core as mx
import mlx.nn as nn
import pytest

from yunshu_engine.kernels import install_registry, scope


@pytest.fixture(autouse=True)
def clean():
    install_registry.restore_all()
    scope.reset()
    yield
    install_registry.restore_all()
    scope.reset()


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.k_proj = nn.QuantizedLinear(64, 32, bias=False, group_size=64, bits=4)
        self.v_proj = nn.QuantizedLinear(64, 32, bias=False, group_size=64, bits=4)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attention()


class _Drafter(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [_Layer(), _Layer()]


def _verify_qmm_bound(drafter):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    from yunshu_engine.blocks import owned
    from yunshu_engine.kernels.omlx import verify_qmm

    verifier = Qwen3_5BatchInvariantForward()
    owned.instance_class(verifier)
    verify_qmm.apply_verify_qmm_patch(nn.Module(), verifier, drafter)


def test_a_drafters_quantized_projections_stay_what_the_exact_class_gates_look_for():
    from yunshu_engine.arch.qwen35 import dflash_ring
    from yunshu_engine.blocks import linear as lane_linear
    from yunshu_engine.kernels import int_code_linear
    from yunshu_engine.kernels.omlx import packed_linear

    drafter = _Drafter()
    mx.eval(drafter.parameters())
    assert dflash_ring._fuse_context_kv(drafter) is not None
    _verify_qmm_bound(drafter)
    q = drafter.layers[0].self_attn.k_proj
    reason = lane_linear.unsupported_reason(q) or ""
    assert not reason.startswith("projection class"), reason
    shape = ((1, 1, 64), mx.bfloat16, (4, 64), None)
    for rule in (int_code_linear._eligible_rule, packed_linear._eligible_rule):
        assert rule(*shape, linear=q) != "not-quantized", rule.__module__
    assert dflash_ring._fuse_context_kv(drafter) is not None


def test_an_engine_whose_load_fails_leaves_no_switches_and_is_not_kept():
    from yunshu_engine.engine import Engine
    from yunshu_engine.kernels import gdn_prefill  # noqa: F401 - binds its switches

    class Failing(Engine):
        def _load_impl(self):
            # as the real load does once it has read the config
            self._kernel_scope.configure("qwen35")
            scope.set_state("qwen35", chunked=False)
            raise RuntimeError("the weights would not load")

    def attempt():
        engine = Failing("/models/test")
        with pytest.raises(RuntimeError, match="would not load"):
            asyncio.run(engine.start())
        return weakref.ref(engine)

    refs = [attempt() for _ in range(2)]
    gc.collect()
    assert scope._STATE == {}, list(scope._STATE)
    assert [r() for r in refs] == [None, None]


def test_the_drafters_qwen4_norms_keep_the_fused_kernel_the_targets_have(monkeypatch):
    """Upstream's Qwen4 MTP head is built of the target's classes, so a class patch served it too."""
    from yunshu_engine.arch.qwen4 import mtp
    from yunshu_engine.kernels.omlx_q4 import gdn_prework

    # the lane and the fused recurrence need Metal; who gets the norm kernel does not
    monkeypatch.setattr(mtp, "configure_lane", lambda lm, drafter, block: ({}, block))
    monkeypatch.setattr(gdn_prework, "apply_qwen35_gdn_prework_patch", lambda *a: True)
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpRMSNorm
    from scripts.research.phaseb_verify import native_tiny

    from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks

    lm = native_tiny()
    drafter = nn.Module()
    drafter.pre_fc_norm_hidden = Qwen4ExpRMSNorm(8)
    hooks = Qwen4Hooks()
    owner = scope.ModelScope("qwen4")
    with scope.model_scope(owner):
        hooks.install_kernels()
        model = nn.Module()
        model.language_model = lm
        hooks.after_load(model)
        hooks.configure_serving(lm, drafter, None)

    def fused(norm):
        return getattr(type(norm).__call__, "_yunshu_fused_norm", False)

    target = next(m for _, m in lm.named_modules() if isinstance(m, Qwen4ExpRMSNorm))
    assert fused(target), "the target itself lost the kernel"
    assert fused(drafter.pre_fc_norm_hidden)
