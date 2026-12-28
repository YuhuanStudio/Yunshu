"""The grouped-GEMM routed prefill is shared: it is taken by structure, only after the module's own self-test.

The engaged kernels need NAX hardware (scripts/research/moe_grouped_probe.py runs them there). Here: the route floor,
the load-time verdict, who gets the path, and that a routed module's outputs come back in route order.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.fixed_host import fixed_host
from yunshu_engine import module_cache
from yunshu_engine.blocks import mlp_experts, owned
from yunshu_engine.kernels import gpu_probe, moe_prefill
from yunshu_engine.kernels import moe_grouped_gemm as grouped
from yunshu_verify import paths

metal = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal required")


@pytest.mark.parametrize(
    "experts,floor", [(8, 2048), (128, 2048), (256, 2048), (512, 4096)]
)
def test_route_floor_is_the_measured_bound_raised_with_the_expert_count(experts, floor):
    assert moe_prefill.route_floor(experts) == floor


def _switch(experts=8, hidden=64, inter=64):
    from mlx_vlm.models.switch_layers import SwitchGLU

    sw = SwitchGLU(hidden, inter, experts)
    sw.set_dtype(mx.bfloat16)
    for name in ("up_proj", "gate_proj", "down_proj"):
        setattr(sw, name, getattr(sw, name).to_quantized(64, 4, "affine"))
    sw.eval()
    mx.eval(sw.parameters())
    return sw


@pytest.fixture
def admitted(monkeypatch):
    """The static gates of an M5, on any device (the GEMM itself is replaced by each test)."""
    monkeypatch.setattr(gpu_probe, "caps", lambda: SimpleNamespace(nax_qualified=True))
    monkeypatch.setitem(grouped._PROBED, "affine", True)


def _stock_rows(mlp, x, inds, num_experts):
    """``routed_rows`` with the GEMMs replaced by the module's own call, rows in the counting sort's order."""
    want = owned.base_class(type(mlp)).__call__(mlp, x, inds)
    tok, ids, inv, _ = moe_prefill._counting_sort_perm(inds, num_experts)
    flat = want.reshape(-1, want.shape[-1])
    return flat[mx.argsort(inv)], inv


@metal
def test_certify_passes_only_a_bit_identical_path(monkeypatch, admitted):
    sw = _switch()
    monkeypatch.setattr(moe_prefill, "routed_rows", _stock_rows)
    assert moe_prefill.certify(sw) is None and moe_prefill.certified(sw)

    other = _switch()

    def off_by_one_ulp(mlp, x, inds, n):
        ys, inv = _stock_rows(mlp, x, inds, n)
        return ys * mx.array(1.0078125, ys.dtype), inv

    monkeypatch.setattr(moe_prefill, "routed_rows", off_by_one_ulp)
    assert moe_prefill.certify(other) == "self_test_differs"
    assert not moe_prefill.certified(other)


@metal
def test_a_device_without_the_kernels_refuses_by_name(monkeypatch):
    monkeypatch.setattr(gpu_probe, "caps", lambda: SimpleNamespace(nax_qualified=False))
    sw = _switch()
    assert moe_prefill.certify(sw) == "device_caps"
    assert not moe_prefill.certified(sw)


@metal
def test_certify_model_decides_once_per_projection_shape(monkeypatch):
    seen = []
    monkeypatch.setattr(moe_prefill, "certify", lambda mlp: seen.append(mlp))
    modules = [
        ("a", SimpleNamespace(switch_mlp=_switch())),
        ("b", SimpleNamespace(switch_mlp=_switch())),
        ("c", SimpleNamespace(switch_mlp=_switch(inter=128))),
        ("d", SimpleNamespace()),
    ]
    lm = SimpleNamespace(named_modules=lambda: modules)
    got = moe_prefill.certify_model(lm)
    assert (got["certified"], got["refused"]) == (3, {})
    assert len(seen) == 2


@metal
def test_only_a_certified_module_takes_the_long_path_and_rows_come_back_in_route_order(
    monkeypatch, admitted
):
    sw = _switch()
    x = (mx.random.normal((1, 256, 64)) * 0.5).astype(mx.bfloat16)
    inds = mx.random.randint(0, 8, (1, 256, 8)).astype(mx.uint32)
    want = sw(x, inds)
    mx.eval(want)
    used = []

    def rows(mlp, x, inds, n):
        used.append(1)
        return _stock_rows(mlp, x, inds, n)

    monkeypatch.setattr(moe_prefill, "routed_rows", rows)
    block = SimpleNamespace(switch_mlp=sw)
    lm = SimpleNamespace(named_modules=lambda: [("m", block)])
    try:
        # a layer with its own decode paths: nothing to own while the module is not certified
        assert mlp_experts.install(lm, short=False)["fused_experts"] == 0
        module_cache.put(sw, "_yunshu_grouped_prefill", True)
        assert (
            mlp_experts.install(lm, short=False)["fused_experts"] == 0
        )  # no short kernels on this plan
        assert owned.is_owned(sw)
        got = sw(x, inds)
        mx.eval(got)
        assert used and mx.array_equal(got, want).item()
        module_cache.put(sw, "_yunshu_grouped_prefill", False)
        used.clear()
        assert mx.array_equal(sw(x, inds), want).item() and not used
    finally:
        owned.disown(sw)


@metal
def test_a_block_that_owns_its_routed_span_keeps_its_switch_module():
    class Block:
        OWNS_ROUTED_SPAN = True

    block = Block()
    block.switch_mlp = _switch()
    module_cache.put(block.switch_mlp, "_yunshu_grouped_prefill", True)
    lm = SimpleNamespace(named_modules=lambda: [("m", block)])
    assert mlp_experts.install(lm)["fused_experts"] == 0
    assert not owned.is_owned(block.switch_mlp)


@metal
def test_a_tiny_moe_checkpoint_gets_a_verdict_at_load_and_serves(monkeypatch):
    """The served install on a real (tiny) routed checkpoint: every switch module has a verdict, none differs, and the
    engine generates. The tiny experts are not of the kernel's geometry, or the device lacks the kernels."""
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "qwen4_moe_small"
    if not model.is_dir():
        model = root / "tiny" / "qwen4_moe_small"
    if not (model / "preprocessor_config.json").is_file():
        pytest.skip("tiny/qwen4_moe_small is not installed")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    verdicts = []
    real = moe_prefill.certify_model

    def recorded(lm):
        verdicts.append(real(lm))
        return verdicts[-1]

    monkeypatch.setattr(moe_prefill, "certify_model", recorded)

    from yunshu_engine.engine import Engine

    async def run():
        engine = Engine(str(model))
        await engine.start()
        try:
            return await engine.generate(
                messages=[{"role": "user", "content": "word " * 600}],
                max_tokens=4,
                temperature=0.0,
                enable_thinking=False,
            )
        finally:
            await engine.stop()

    with fixed_host(monkeypatch):
        assert asyncio.run(run())
    assert verdicts and verdicts[0]["certified"] + sum(verdicts[0]["refused"].values())
    assert "self_test_differs" not in verdicts[0]["refused"]


class _Holder:
    """A block that hangs its routed experts on ``switch_glu`` (Gemma 4 MoE)."""

    def __init__(self, sw):
        self.switch_glu = sw


def _gelu_switch():
    import mlx.nn as nn

    class GeGLU(nn.Module):
        def __call__(self, up, gate):
            return nn.gelu(gate) * up

    sw = _switch()
    sw.activation = GeGLU()
    return sw


@metal
def test_a_module_is_found_by_its_shape_and_another_activation_takes_the_grouped_path(
    monkeypatch, admitted
):
    sw = _gelu_switch()
    lm = SimpleNamespace(named_modules=lambda: [("m", _Holder(sw))])
    monkeypatch.setattr(moe_prefill, "routed_rows", _stock_rows)
    got = moe_prefill.certify_model(lm)
    assert (got["certified"], got["refused"]) == (1, {})
    try:
        # the short kernels refuse the activation; the certified module is owned for the long path all the same
        found = mlp_experts.install(lm)
        assert found == {"fused_experts": 0, "refused": {"activation": 1}}
        assert owned.is_owned(sw)
        used = []
        monkeypatch.setattr(
            moe_prefill, "switch_outputs", lambda *a: used.append(1) or None
        )
        x = mx.zeros((1, 64, 64), mx.bfloat16)
        sw(x, mx.zeros((1, 64, 8), mx.uint32))
        assert used
    finally:
        owned.disown(sw)


@metal
def test_what_cannot_enter_is_counted_with_its_reason(monkeypatch, admitted):
    from yunshu_engine import engagement, fallbacks

    class SwitchMLP:  # two projections, no gate
        def __call__(self, x, inds):
            return x

    raising = _switch()

    def boom(*a):
        raise TypeError("needs weights")

    class DeepseekSwitch(type(_switch())):
        def __call__(self, x, indices, weights):
            return x

    own = _switch()
    own.__class__ = DeepseekSwitch
    holders = [_Holder(SwitchMLP()), _Holder(own), _Holder(raising)]
    lm = SimpleNamespace(
        named_modules=lambda: [(str(i), h) for i, h in enumerate(holders)]
    )
    monkeypatch.setattr(moe_prefill, "routed_rows", boom)
    engagement.reset()
    fallbacks.reset()
    got = moe_prefill.certify_model(lm)
    assert got["certified"] == 0
    assert got["refused"] == {
        "switch_layout": 1,
        "own_call": 1,
        "self_test_error:TypeError": 1,
    }
    assert engagement.snapshot()["moe_prefill_grouped.refused.own_call"]["count"] == 1
    recorded = fallbacks.counts()["moe_prefill_grouped_refused"]
    assert recorded["count"] == 3  # every refusal recorded, not just the first (B-506)
    assert not moe_prefill.certified(raising)


def test_a_copied_modules_marks_do_not_count_and_a_new_self_test_clears_an_old_pass():
    original = SimpleNamespace()
    module_cache.put(original, "_yunshu_grouped_prefill", True)
    copy = SimpleNamespace(
        **vars(original)
    )  # as dflash_fast._copy_with copies __dict__
    assert moe_prefill.certified(original) and not moe_prefill.certified(copy)
    assert moe_prefill.certify(original) == "switch_layout"
    assert not moe_prefill.certified(original)


@metal
def test_installing_again_updates_the_short_kernel_mark_of_an_owned_module():
    sw = _switch()
    module_cache.put(sw, "_yunshu_grouped_prefill", True)
    lm = SimpleNamespace(named_modules=lambda: [("m", SimpleNamespace(switch_mlp=sw))])
    try:
        mlp_experts.install(lm)
        assert module_cache.get(sw, "_yunshu_short_kernels") is True
        mlp_experts.install(lm, short=False)
        assert module_cache.get(sw, "_yunshu_short_kernels") is False
    finally:
        owned.disown(sw)


@pytest.mark.parametrize(
    "module,cls",
    [("moondream3", "MoEMLP"), ("diffusion_gemma", "Experts"), ("ergo", "Experts")],
)
def test_a_block_that_runs_its_own_switch_projections_is_counted(module, cls):
    """moondream3, diffusion_gemma, ergo: no call object to route, so the refusal is all there is to say (B-506)."""
    import importlib

    from mlx_vlm.models.switch_layers import SwitchLinear

    kind = getattr(importlib.import_module(f"mlx_vlm.models.{module}.language"), cls)
    block = kind.__new__(kind)
    nn_init = __import__("mlx.nn", fromlist=["Module"]).Module.__init__
    nn_init(block)
    block.first = SwitchLinear(8, 16, 2, bias=False)
    block.second = SwitchLinear(16, 8, 2, bias=False)
    lm = SimpleNamespace(named_modules=lambda: [("m", block)])
    assert moe_prefill.routed_modules(lm) == [(block, block)]
    from yunshu_engine import fallbacks

    fallbacks.reset()
    got = moe_prefill.certify_model(lm)
    assert (got["certified"], got["refused"]) == (0, {"switch_layout": 1})
    recorded = fallbacks.counts()["moe_prefill_grouped_refused"]
    assert recorded["count"] == 1  # the family gets its reason (B-506)
    assert recorded["first"] == f"{cls}: switch_layout"


@metal
def test_llama4s_routed_block_gives_the_stock_bits_on_the_short_kernel():
    """llama4 hangs its SwitchGLU on ``experts``, so it takes the short fused kernel since the path is found by shape
    (B-506 G2): a tiny block of its own classes, 4-bit experts, decode-sized calls, before and after the install."""
    from mlx_vlm.models.llama4.language import MoE

    config = SimpleNamespace(
        hidden_size=64,
        intermediate_size=128,
        num_local_experts=8,
        num_experts_per_tok=1,
    )
    block = MoE(config)
    block.set_dtype(mx.bfloat16)
    for name in ("up_proj", "gate_proj", "down_proj"):
        sw = block.experts
        setattr(sw, name, getattr(sw, name).to_quantized(64, 4, "affine"))
    block.eval()
    mx.eval(block.parameters())
    keys = mx.random.split(mx.random.key(3), 3)
    inputs = [
        (mx.random.normal((b, n, 64), key=k) * 0.7).astype(mx.bfloat16)
        for (b, n), k in zip([(1, 1), (2, 1), (1, 7)], keys, strict=True)
    ]
    stock = [block(x) for x in inputs]
    mx.eval(stock)
    lm = SimpleNamespace(named_modules=lambda: [("m", block)])
    try:
        assert mlp_experts.install(lm)["fused_experts"] == 1
        before = mlp_experts.STATS["calls"]
        for x, want in zip(inputs, stock, strict=True):
            got = block(x)
            mx.eval(got)
            assert got.dtype == want.dtype and mx.array_equal(got, want).item()
        assert mlp_experts.STATS["calls"] == before + len(inputs)
    finally:
        owned.disown(block.experts)


def test_which_of_the_five_routed_families_take_the_short_expert_kernel():
    """llama4, dots1, klear and afmoe take the short expert kernel, muse_spark's PreciseSwiGLU refuses it
    (B-506 G2). The bit comparison against upstream needs mx.quantize, which commits a Metal buffer, so a
    CPU run can only list (the spec's else clause) and the llama4 comparison stays with the Metal test
    above. rule() reads attributes only, so the real blocks are built here and only the affine 4-bit
    state is faked: the verdicts are the ones the real quantization gives (step 0 reproduced them)."""
    import importlib

    import mlx.nn as nn

    class FakeAffine(nn.Module):
        """An affine 4-bit projection as attributes only: what rule() reads, nothing more."""

        mode = "affine"
        bits = 4
        group_size = 64

        def __init__(self, weight):
            super().__init__()
            self.weight = weight
            self.scales = mx.zeros(
                (*weight.shape[:-1], weight.shape[-1] // self.group_size),
                dtype=mx.bfloat16,
            )
            self.biases = self.scales

    recipes = {
        "llama4": (
            "MoE",
            SimpleNamespace(
                hidden_size=64,
                intermediate_size=128,
                num_local_experts=8,
                num_experts_per_tok=1,
            ),
        ),
        "dots1": (
            "Dots1MoE",
            SimpleNamespace(
                num_experts_per_tok=1,
                n_shared_experts=1,
                hidden_size=64,
                moe_intermediate_size=64,
                n_routed_experts=8,
                norm_topk_prob=True,
                routed_scaling_factor=1.0,
                n_group=1,
                topk_group=1,
                mlp_bias=False,
            ),
        ),
        "klear": (
            "KlearSparseMoeBlock",
            SimpleNamespace(
                norm_topk_prob=True,
                num_experts=8,
                num_experts_per_tok=1,
                hidden_size=64,
                moe_intermediate_size=64,
                n_shared_experts=1,
            ),
        ),
        "afmoe": (
            "AfmoeMoE",
            SimpleNamespace(
                num_experts=8,
                num_experts_per_tok=1,
                route_norm=True,
                route_scale=1.0,
                score_func="softmax",
                n_group=1,
                topk_group=1,
                hidden_size=64,
                moe_intermediate_size=64,
                num_shared_experts=1,
            ),
        ),
        "muse_spark": (
            "MoE",
            SimpleNamespace(
                hidden_size=64,
                moe_hidden_size=32,
                num_local_experts=8,
                num_experts_per_tok=1,
                routed_scaling_factor=1.0,
                output_multiplier=1.0,
                rms_norm_eps=1e-5,
                moe_intermediate_size=64,
                post_norm_eps=1e-5,
            ),
        ),
    }
    verdicts = {}
    for family, (cls, config) in recipes.items():
        kind = getattr(
            importlib.import_module(f"mlx_vlm.models.{family}.language"), cls
        )
        block = kind(config)
        sw = block.experts
        listed = moe_prefill.routed_modules(
            SimpleNamespace(named_modules=lambda: [("m", block)])
        )
        assert any(value is sw for _, value in listed), (family, listed)
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(sw, name, FakeAffine(getattr(sw, name).weight))
        verdicts[family] = mlp_experts.rule(sw)
    assert verdicts == {
        "llama4": None,
        "dots1": None,
        "klear": None,
        "afmoe": None,
        "muse_spark": "activation",
    }
