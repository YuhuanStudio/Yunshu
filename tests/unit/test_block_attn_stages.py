"""staged_gqa: the stages a family adds to plain GQA (output gate, norms after rope, a sub-norm, no rope) are one block.

Tiny real attention classes of seven architectures (mlx-lm and mlx-vlm, built from their own classes with a namespace of the
config fields each reads): the plan probe names ``staged_gqa``, ``registry.bind`` accepts it (the bind self-check: native ==
the module's forward within ATTENTION_CHECK_RTOL), and native == the module on a prompt then one decoded token with a cache.
A stage the block does not compute still keeps the module's own forward."""

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_map  # noqa: E402

from yunshu_engine.arch.plan_probes import attention as probe  # noqa: E402
from yunshu_engine.blocks import registry  # noqa: E402

D, H, HKV, HD = 32, 4, 2, 16


def test_sliding_rows_keep_the_upstream_forward_for_merged_head_norms():
    from mlx_vlm.models.olmo3.config import ModelConfig
    from mlx_vlm.models.olmo3.language import Olmo3Attention

    from yunshu_engine.blocks.attn_stages import StagedGQA
    from yunshu_engine.blocks.attn_window import SlidingWindowAttention

    cfg = ModelConfig(
        model_type="olmo3",
        num_hidden_layers=1,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        vocab_size=100,
        max_position_embeddings=512,
        rope_theta=10000,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["sliding_attention"],
        sliding_window=64,
    )
    attention = Olmo3Attention(cfg, 0)
    with pytest.raises(ValueError, match="not a per-head norm"):
        StagedGQA(attention)
    block = SlidingWindowAttention.bind(attention, cfg)
    assert not block.stackable
    x = mx.ones((1, 1, 64))
    assert mx.array_equal(block.native(x), attention(x)).item()


def _randomize(module):
    """Norm weights are ones by default: a skipped norm or gate must be visible in the output."""
    keys = iter(mx.random.split(mx.random.key(7), 400))
    module.update(
        tree_map(
            lambda p: (
                p + 0.4 * mx.random.normal(p.shape, key=next(keys)).astype(p.dtype)
                if p.dtype != mx.uint8
                else p
            ),
            module.parameters(),
        )
    )
    return module


def _afmoe(local):
    from mlx_lm.models.afmoe import Attention

    args = SimpleNamespace(
        hidden_size=D,
        num_attention_heads=H,
        num_key_value_heads=HKV,
        head_dim=HD,
        rms_norm_eps=1e-5,
        rope_theta=1e4,
        rope_scaling=None,
        max_position_embeddings=512,
    )
    return Attention(args, is_local_attention=local)


def _laguna():
    from mlx_lm.models.laguna import Attention

    args = SimpleNamespace(
        hidden_size=D, num_attention_heads_per_layer=[H], num_key_value_heads=HKV, head_dim=HD, gating=True, layer_types=["full_attention"],
        qkv_bias=False, attention_bias=False, rms_norm_eps=1e-6, rope_parameters={}, partial_rotary_factor=None, max_position_embeddings=512,
    )  # fmt: skip
    return Attention(args, 0)


def _step3p5():
    from mlx_lm.models.step3p5 import Step3p5Attention

    args = SimpleNamespace(
        hidden_size=D, layer_types=["full_attention"], attention_other_setting=None, num_attention_heads=H, num_attention_groups=HKV, head_dim=HD,
        rms_norm_eps=1e-5, use_head_wise_attn_gate=True, rope_theta=1e4, partial_rotary_factors=None, yarn_only_types=None, rope_scaling=None,
        max_position_embeddings=512,
    )  # fmt: skip
    return Step3p5Attention(args, 0)


def _bitnet():
    from mlx_lm.models.bitnet import Attention

    args = SimpleNamespace(
        hidden_size=H * HD,
        num_attention_heads=H,
        num_key_value_heads=HKV,
        head_dim=HD,
        attention_bias=False,
        rope_theta=1e4,
        rope_traditional=False,
        rope_scaling=None,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
    )
    m = Attention(args)
    m.q_proj.weight = mx.random.randint(
        0, 255, m.q_proj.weight.shape, key=mx.random.key(3)
    ).astype(mx.uint8)
    for p in (m.k_proj, m.v_proj, m.o_proj):
        p.weight = mx.random.randint(
            0, 255, p.weight.shape, key=mx.random.key(4)
        ).astype(mx.uint8)
    return m


def _hunyuan():
    from mlx_lm.models.hunyuan_v1_dense import Attention

    args = SimpleNamespace(
        hidden_size=D,
        num_attention_heads=H,
        num_key_value_heads=HKV,
        head_dim=HD,
        attention_bias=False,
        use_qk_norm=True,
        rms_norm_eps=1e-5,
        rope_theta=1e4,
        rope_scaling=None,
    )
    return Attention(args)


def _hrm():
    from mlx_vlm.models.hrm_text.language import HrmTextAttention

    cfg = SimpleNamespace(
        hidden_size=D,
        num_attention_heads=H,
        num_key_value_heads=HKV,
        head_dim=HD,
        attention_bias=False,
        rope_theta=1e4,
    )
    return HrmTextAttention(cfg)


def _lfm3():
    from mlx_vlm.models.lfm3.language import Attention

    cfg = SimpleNamespace(
        hidden_size=D,
        num_attention_heads=H,
        num_key_value_heads=HKV,
        head_dim=HD,
        norm_eps=1e-5,
        rope_parameters={"full_attention": {"rope_theta": 1e4}},
    )
    return Attention(cfg, "full_attention")


CASES = {
    "afmoe_global": lambda: _afmoe(False),
    "afmoe_local": lambda: _afmoe(True),
    "laguna": _laguna,
    "step3p5": _step3p5,
    "bitnet": _bitnet,
    "hunyuan_v1_dense": _hunyuan,
    "hrm_text": _hrm,
    "lfm3": _lfm3,
}


@pytest.fixture(autouse=True)
def _fresh():
    registry.reset_self_check_cache()


def _build(name):
    m = CASES[name]()
    return m if name == "bitnet" else _randomize(m)


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_probe_names_the_block_and_bind_passes_the_self_check(name):
    module = _build(name)
    choice = probe.attention_kind(module, {}, 0)
    assert (choice.kind, choice.unsupported) == ("staged_gqa", "")
    block = registry.bind("attention", "staged_gqa", module, {}, 0)
    assert block.kind == "staged_gqa"


@pytest.mark.parametrize("name", sorted(CASES))
def test_native_equals_the_module_on_a_prompt_then_a_decoded_token(name):
    from mlx_lm.models.cache import KVCache

    module = _build(name)
    block = registry.bind("attention", "staged_gqa", module, {}, 0)
    width = registry.projection_input(module.q_proj)[0]
    x = mx.random.normal((1, 6, width), key=mx.random.key(2)).astype(
        registry.projection_input(module.q_proj)[1]
    )
    ref, got = KVCache(), KVCache()
    for step in (x[:, :5], x[:, 5:]):
        mask = "causal" if step.shape[1] > 1 else None
        want, have = module(step, mask, ref), block.native(step, mask, got)
        mx.eval(want, have)
        scale = float(mx.max(mx.abs(want)).item())
        assert float(mx.max(mx.abs(want - have)).item()) <= 1e-3 * scale


def test_a_stage_the_block_skips_is_refused_and_a_stage_it_does_not_know_keeps_the_forward():
    m = _build("hrm_text")

    class _Skipping(type(m)):
        def __call__(self, x, mask=None, cache=None):
            return super().__call__(x, mask, cache) * 1.5  # a scale no stage declares

    skipped = _Skipping(
        SimpleNamespace(
            hidden_size=D,
            num_attention_heads=H,
            num_key_value_heads=HKV,
            head_dim=HD,
            attention_bias=False,
            rope_theta=1e4,
        )
    )
    skipped.update(m.parameters())
    # no gate activation reproduces it, or the self-check refuses
    with pytest.raises((registry.BindRefusedError, ValueError)):
        registry.bind("attention", "staged_gqa", skipped, {}, 0)
    m.temperature = mx.ones((H,))  # an own parameter no block computes
    choice = probe.attention_kind(m, {}, 0)
    assert choice.kind == "other" and "temperature" in choice.unsupported


def test_the_dense_layer_does_not_take_the_kind():
    from yunshu_engine.round_driver import dense

    assert not dense._executable("attention", "staged_gqa")


def test_no_stage_keeps_the_old_kinds():
    plain = nn.Module()
    for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
        setattr(plain, n, nn.Linear(D, D, bias=False))
    plain.rope = nn.RoPE(HD)
    assert probe.attention_kind(plain, {}, 0).kind == "plain_gqa"
    plain.q_norm, plain.k_norm = nn.RMSNorm(HD), nn.RMSNorm(HD)
    assert probe.attention_kind(plain, {}, 0).kind == "qk_norm_gqa"


def _gemma4(layer_idx, *, k_eq_v=False, shared=False):
    from mlx_vlm.models.gemma4.language import Attention

    cfg = SimpleNamespace(
        layer_types=["full_attention"] * 4, global_head_dim=HD, head_dim=HD, hidden_size=D, num_attention_heads=H, attention_k_eq_v=k_eq_v,
        num_global_key_value_heads=HKV, per_layer_config=None, num_key_value_heads=HKV, rms_norm_eps=1e-6, rope_traditional=False,
        rope_parameters={"full_attention": {"rope_theta": 1e4, "rope_type": "default"}}, max_position_embeddings=512, num_hidden_layers=4,
        num_kv_shared_layers=2,
    )  # fmt: skip
    return _randomize(Attention(cfg, layer_idx, kv_shared_only=shared))


@pytest.mark.parametrize("k_eq_v", [False, True])
def test_gemma4_global_attention_with_value_norm_and_the_shared_layer_that_reads_its_keys(
    k_eq_v,
):
    from mlx_lm.models.cache import KVCache

    owner, reader = _gemma4(0, k_eq_v=k_eq_v), _gemma4(3, k_eq_v=k_eq_v, shared=True)
    assert probe.attention_kind(owner, {}, 0).kind == "staged_gqa"
    cfg = {"num_kv_shared_layers": 2}
    assert probe.attention_kind(reader, cfg, 3).kind == "kv_shared_attention"
    own_block = registry.bind("attention", "staged_gqa", owner, {}, 0)
    read_block = registry.bind("attention", "kv_shared_attention", reader, {}, 3)
    x = mx.random.normal((1, 5, D), key=mx.random.key(2))
    ref, got = KVCache(), KVCache()
    want, have = owner(x, "causal", ref), own_block.native(x, "causal", got)
    mx.eval(want[0], have[0])
    assert float(mx.max(mx.abs(want[0] - have[0])).item()) <= 1e-3 * float(
        mx.max(mx.abs(want[0])).item()
    )
    assert len(have) == 3 and tuple(have[1][0].shape) == tuple(want[1][0].shape)
    y = mx.random.normal((1, 5, D), key=mx.random.key(3))
    w2 = reader(y, "causal", None, shared_kv=want[1], offset=want[2])
    h2 = read_block.native(y, "causal", None, shared_kv=have[1], offset=have[2])
    mx.eval(w2[0], h2[0])
    assert float(mx.max(mx.abs(w2[0] - h2[0])).item()) <= 1e-3 * float(
        mx.max(mx.abs(w2[0])).item()
    )


def test_qk_norm_gqa_has_a_native_call_that_passes_the_self_check():
    from mlx_lm.models.qwen3 import Attention

    args = SimpleNamespace(
        hidden_size=D,
        num_attention_heads=H,
        num_key_value_heads=HKV,
        head_dim=HD,
        rms_norm_eps=1e-6,
        rope_theta=1e4,
        rope_scaling=None,
        max_position_embeddings=512,
    )
    module = _randomize(Attention(args))
    assert probe.attention_kind(module, {}, 0).kind == "qk_norm_gqa"
    block = registry.bind("attention", "qk_norm_gqa", module, {}, 0)
    x = mx.random.normal((1, 5, D), key=mx.random.key(2))
    want, have = module(x, "causal", None), block.native(x, "causal", None)
    assert float(mx.max(mx.abs(want - have)).item()) <= 1e-3 * float(
        mx.max(mx.abs(want)).item()
    )


def test_a_layer_that_passes_position_ids_after_the_cache_reaches_the_block():
    from types import SimpleNamespace as NS

    from yunshu_engine.blocks.native import BlockedAttention

    module = _build("lfm3")
    block = registry.bind("attention", "staged_gqa", module, {}, 0)
    bound = NS(attention=lambda i: block)
    wrapped = BlockedAttention(module, bound, 0)
    x = mx.random.normal((1, 5, D), key=mx.random.key(2))
    # (x, mask, cache, position_ids)
    want, have = module(x, "causal", None, None), wrapped(x, "causal", None, None)
    assert float(mx.max(mx.abs(want - have)).item()) <= 1e-3 * float(
        mx.max(mx.abs(want)).item()
    )


def test_the_kv_probe_knows_the_staged_kind():
    from yunshu_engine.arch.plan_probes import kv

    module = _build("hrm_text")
    assert (
        kv.kv_kind(probe.attention_kind(module, {}, 0), module, {}, 0).kind
        == "slot_ragged"
    )


def test_a_qk_norm_block_bound_on_a_module_with_a_value_norm_is_refused():
    """v_norm is parameterless (no tensor in the module's parameters), so only a structural check sees that the block would skip it."""
    from mlx_lm.models.qwen3 import Attention

    args = SimpleNamespace(
        hidden_size=D,
        num_attention_heads=H,
        num_key_value_heads=HKV,
        head_dim=HD,
        rms_norm_eps=1e-6,
        rope_theta=1e4,
        rope_scaling=None,
        max_position_embeddings=512,
    )
    module = _randomize(Attention(args))
    module.v_norm = nn.RMSNorm(HD, eps=1e-6)
    module.v_norm.weight = mx.ones((HD,))
    registry.reset_self_check_cache()
    with pytest.raises(registry.BindRefusedError, match="v_norm"):
        registry.bind("attention", "qk_norm_gqa", module, {}, 0)
    scale_free = _gemma4(0)  # Gemma-4's own value norm has no weight at all
    with pytest.raises(registry.BindRefusedError, match="v_norm"):
        registry.bind("attention", "qk_norm_gqa", scale_free, {}, 0)
    assert (
        registry.bind("attention", "staged_gqa", scale_free, {}, 0).kind == "staged_gqa"
    )


def test_phi3_fused_qkv_and_phi_dense_output_projections_bind():
    from types import SimpleNamespace as NS

    from mlx_lm.models.phi3 import Attention

    args = NS(hidden_size=D, num_attention_heads=H, num_key_value_heads=HKV, max_position_embeddings=512, original_max_position_embeddings=512,
              rope_theta=1e4, rope_traditional=False, rope_scaling=None, partial_rotary_factor=1.0, num_hidden_layers=2)  # fmt: skip
    module = _randomize(Attention(args))
    assert probe.attention_kind(module, {}, 0).kind == "staged_gqa"
    block = registry.bind("attention", "staged_gqa", module, {}, 0)
    x = mx.random.normal((1, 5, D), key=mx.random.key(2))
    want, have = module(x, "causal", None), block.native(x, "causal", None)
    assert float(mx.max(mx.abs(want - have)).item()) <= 1e-3 * float(
        mx.max(mx.abs(want)).item()
    )
    # Phi: separate q / k / v and an output projection named dense
    plain = nn.Module()
    for n in ("q_proj", "k_proj", "v_proj", "dense"):
        setattr(plain, n, nn.Linear(D, D, bias=False))
    plain.rope = nn.RoPE(HD)
    assert probe.attention_kind(plain, {}, 0).kind == "staged_gqa"


def test_a_module_without_a_scale_attribute_fails_the_bind_instead_of_running_unchecked():
    """The bind self-check skips a module it cannot call bare; the block must not then fail at the first served token (PhiAttention scales inside its forward)."""
    plain = nn.Module()
    for n in ("q_proj", "k_proj", "v_proj", "dense"):
        setattr(plain, n, nn.Linear(D, D, bias=False))
    plain.rope = nn.RoPE(HD)
    plain.n_heads = plain.n_kv_heads = H
    with pytest.raises(ValueError, match="scale"):
        registry.bind("attention", "staged_gqa", plain, {}, 0)
    plain.o_proj = nn.Linear(D, D, bias=False)
    with pytest.raises(AttributeError, match="scale"):
        registry.bind("attention", "plain_gqa", plain, {}, 0)


def test_lfm2_out_proj_with_q_layernorm_before_rope_and_spark_fused_q_k_v_proj_bind():
    """Spellings of stages the block already computes: LFM2 (out_proj, q_layernorm / k_layernorm before rope), Spark (q_k_v_proj fused, g_proj gate, out_proj)."""
    from types import SimpleNamespace as NS

    from mlx_lm.models.lfm2 import Attention as Lfm2

    lfm2 = _randomize(
        Lfm2(
            NS(
                hidden_size=D,
                num_attention_heads=H,
                num_key_value_heads=HKV,
                norm_eps=1e-5,
                rope_theta=1e4,
                rope_parameters={"rope_theta": 1e4},
            )
        )
    )
    assert probe.attention_kind(lfm2, {}, 0).kind == "staged_gqa"
    cases = [lfm2]
    try:
        from mlx_vlm.models.spark2_5.language import Attention as Spark

        cfg = NS(hidden_size=D, num_attention_heads=H, num_key_value_heads=HKV, head_dim=HD, attention_bias=False, headwise_attn_output_gate=True,
                 gate_attn_act_mode="sigmoid", layer_types=["full_attention"], sliding_window=None, rope_for=lambda t: (HD, 1e4))  # fmt: skip
        spark = _randomize(Spark(cfg, 0))
    except ImportError:
        spark = None
    if spark is not None:
        assert probe.attention_kind(spark, {}, 0).kind == "staged_gqa"
        cases.append(spark)
    for module in cases:
        registry.reset_self_check_cache()
        block = registry.bind("attention", "staged_gqa", module, {}, 0)
        x = mx.random.normal((1, 5, D), key=mx.random.key(2))
        want, have = module(x, "causal", None), block.native(x, "causal", None)
        assert float(mx.max(mx.abs(want - have)).item()) <= 1e-3 * float(
            mx.max(mx.abs(want)).item()
        )


def test_a_layer_whose_attention_is_named_attn_binds_gpt_bigcode_c_attn_no_rope_and_openelm_fused_qkv():
    """GPT-BigCode (``attn``, c_attn fused, c_proj output, no rope: learned positions) and OpenELM (``attn``, qkv_proj, out_proj, q/k norms)."""
    from types import SimpleNamespace as NS

    from mlx_lm.models import gpt_bigcode, openelm

    from yunshu_engine.arch.plan import BlockChoice, LayerPlan, LayerSpec
    from yunshu_engine.blocks.bind import bind_plan
    from yunshu_engine.blocks.native import install

    big = _randomize(
        gpt_bigcode.Attention(
            NS(n_embd=D, n_head=H, multi_query=True, attention_bias=True)
        )
    )
    elm = _randomize(
        openelm.Attention(
            NS(
                head_dim=HD,
                model_dim=D,
                num_query_heads=[H],
                num_kv_heads=[HKV],
                normalize_qk_projections=True,
                rms_norm_eps=1e-6,
                rope_freq_constant=1e4,
            ),
            0,
        )
    )
    for module in (big, elm):
        registry.reset_self_check_cache()
        assert probe.attention_kind(module, {}, 0).kind == "staged_gqa"
        block = registry.bind("attention", "staged_gqa", module, {}, 0)
        x = mx.random.normal((1, 5, D), key=mx.random.key(2))
        want, have = module(x, "causal", None), block.native(x, "causal", None)
        assert float(mx.max(mx.abs(want - have)).item()) <= 1e-3 * float(
            mx.max(mx.abs(want)).item()
        )
        layer = nn.Module()
        layer.attn = module  # the attention sits under ``attn``, not ``self_attn``
        spec = LayerSpec(
            0,
            BlockChoice("staged_gqa"),
            BlockChoice("other", unsupported="x"),
            BlockChoice("slot_ragged"),
        )
        bound = bind_plan(
            [layer], LayerPlan((spec,)), {}, frozenset({("attention", "staged_gqa")})
        )
        assert bound.attention(0) is not None
        handle = install([layer], bound)
        assert type(layer.attn).__name__ == "BlockedAttention" and handle.count == 1
        handle.restore()
        assert layer.attn is module


def test_an_attn_child_that_is_not_an_attention_with_projections_is_not_taken():
    from yunshu_engine.blocks.stage_names import attention_attr

    layer = nn.Module()
    # a compressed / mixer attention without the projections the blocks read
    layer.attn = nn.Module()
    assert attention_attr(layer) is None


def test_a_module_called_with_arguments_the_block_does_not_take_keeps_its_own_forward():
    """Qwen3-Omni: the text attention takes position_embeddings (multimodal rotary). The qk_norm native passed them on to a call that has no such argument and the
    server did not load; the staged block refuses the bind, the qk_norm block runs the module itself."""
    from mlx_lm.models.qwen3 import Attention

    args = SimpleNamespace(
        hidden_size=D,
        num_attention_heads=H,
        num_key_value_heads=HKV,
        head_dim=HD,
        rms_norm_eps=1e-6,
        rope_theta=1e4,
        rope_scaling=None,
        max_position_embeddings=512,
    )

    class WithPositions(Attention):
        def __call__(self, x, mask=None, cache=None, position_embeddings=None):
            assert position_embeddings is not None
            return super().__call__(x, mask, cache)

    module = _randomize(WithPositions(args))
    with pytest.raises(ValueError, match="position_embeddings"):
        registry.bind("attention", "staged_gqa", module, {}, 0)
    from types import SimpleNamespace as NS

    from yunshu_engine.blocks.native import BlockedAttention

    block = registry.bind("attention", "qk_norm_gqa", module, {}, 0)
    wrapped = BlockedAttention(module, NS(attention=lambda i: block), 0)
    x = mx.random.normal((1, 5, D), key=mx.random.key(2))
    # the layer's keyword is not in the native signature: the module runs itself
    assert bool(
        mx.array_equal(
            wrapped(x, "causal", None, position_embeddings=1),
            Attention.__call__(module, x, "causal", None),
        )
    )
