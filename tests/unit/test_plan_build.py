"""Unit tests for plan assembly (MODM DESIGN section 2, M-5): build_plan + log_plan. Pure python, no mlx."""

from types import SimpleNamespace

from yunshu_engine import fallbacks
from yunshu_engine.arch import plan_build
from yunshu_engine.arch.plan import LayerPlan


def _attn(**extra):
    return SimpleNamespace(q_proj=1, k_proj=1, v_proj=1, o_proj=1, rope=1, **extra)


def _mlp(**extra):
    return SimpleNamespace(gate_proj=1, up_proj=1, down_proj=1, **extra)


def _layer(attn=None, mlp=None, linear=None):
    layer = SimpleNamespace(mlp=mlp if mlp is not None else _mlp())
    if linear is not None:
        layer.linear_attn = linear
    else:
        layer.self_attn = attn if attn is not None else _attn()
    return layer


def _lm(*layers):
    return SimpleNamespace(model=SimpleNamespace(layers=list(layers)))


class _Logger:
    def __init__(self):
        self.lines = []

    def info(self, msg):
        self.lines.append(msg)


def _fresh_fallbacks():
    fallbacks.reset()


def test_plain_dense_counts_and_no_unsupported():
    lm = _lm(_layer(), _layer())
    plan = plan_build.build_plan(lm, {})
    assert isinstance(plan, LayerPlan)
    assert plan.counts() == {
        "attention:plain_gqa": 2,
        "mlp:swiglu_dense": 2,
        "kv:slot_ragged": 2,
    }
    assert plan.unsupported == ""


def test_qwen3_like_qk_norm_layers():
    qk = _attn(q_norm=1, k_norm=1)
    lm = _lm(_layer(attn=qk), _layer(attn=qk))
    plan = plan_build.build_plan(lm, {})
    assert plan.counts() == {
        "attention:qk_norm_gqa": 2,
        "mlp:swiglu_dense": 2,
        "kv:slot_ragged": 2,
    }
    assert plan.unsupported == ""


def test_gemma_like_layer_types_mix():
    lm = _lm(_layer(), _layer())
    cfg = {"layer_types": ["sliding_attention", "full_attention"]}
    plan = plan_build.build_plan(lm, cfg)
    assert plan.counts() == {
        "attention:sliding_window_attention": 1,
        "attention:plain_gqa": 1,
        "mlp:swiglu_dense": 2,
        "kv:rotating_window": 1,
        "kv:slot_ragged": 1,
    }
    assert plan.unsupported == ""


def test_mla_moe_config_mixes_dense_and_routed_mlp():
    lm = _lm(_layer(), _layer(mlp=_mlp(switch_mlp=1)))
    cfg = {"kv_lora_rank": 512, "n_routed_experts": 8, "first_k_dense_replace": 1}
    plan = plan_build.build_plan(lm, cfg)
    assert plan.counts() == {
        "attention:mla_attention": 2,
        "mlp:swiglu_dense": 1,
        "mlp:routed_moe": 1,
        "kv:mla_latent": 2,
    }
    assert plan.unsupported == ""


def test_gdn_hybrid_layers():
    gdn = SimpleNamespace(conv1d=1, A_log=1, **vars(_attn()))
    lm = _lm(_layer(linear=gdn), _layer())
    cfg = {"layer_types": ["linear_attention", "full_attention"]}
    plan = plan_build.build_plan(lm, cfg)
    assert plan.counts() == {
        "attention:gated_delta": 1,
        "attention:plain_gqa": 1,
        "mlp:swiglu_dense": 2,
        "kv:recurrent_state": 1,
        "kv:slot_ragged": 1,
    }
    assert plan.unsupported == ""


def test_missing_projection_reports_layer_and_block():
    broken = SimpleNamespace(q_proj=1, k_proj=1, v_proj=1, rope=1)
    plan = plan_build.build_plan(_lm(_layer(attn=broken)), {})
    assert plan.unsupported == "layer 0 attention: attention lacks o_proj"


def test_object_without_decoder_body_gives_empty_plan():
    plan = plan_build.build_plan(SimpleNamespace(), {})
    assert plan == LayerPlan(())
    assert plan.counts() == {}
    assert plan.unsupported == "no decoder layers"


def test_log_plan_logs_summary_and_records_one_fallback_per_distinct_reason():
    _fresh_fallbacks()
    no_o = SimpleNamespace(q_proj=1, k_proj=1, v_proj=1, rope=1)
    # (a bare up / down pair is the plain_mlp kind)
    no_gate = SimpleNamespace(up_proj=1, mid_proj=1)
    lm = _lm(
        _layer(attn=no_o),
        _layer(attn=no_o),
        _layer(mlp=no_gate),
    )
    plan = plan_build.build_plan(lm, {})
    logger = _Logger()
    plan_build.log_plan(plan, logger)

    assert logger.lines == [plan.summary()]
    counts = fallbacks.counts()
    assert counts["plan_unsupported"]["count"] == 2
    assert counts["plan_unsupported"]["first"] == "attention lacks o_proj"


def test_log_plan_records_nothing_for_plannable_plan():
    _fresh_fallbacks()
    plan = plan_build.build_plan(_lm(_layer()), {})
    logger = _Logger()
    plan_build.log_plan(plan, logger)
    assert len(logger.lines) == 1
    assert "plan_unsupported" not in fallbacks.counts()


def test_decoder_parts_returns_body_and_the_head_owner():
    from types import SimpleNamespace

    from yunshu_engine.blocks.decoder import decoder_parts

    body = SimpleNamespace(layers=[1])
    mlx_lm_model = SimpleNamespace(model=body, lm_head=object())
    wrapped = SimpleNamespace(model=mlx_lm_model)
    assert decoder_parts(wrapped) == (body, mlx_lm_model)
    assert decoder_parts(mlx_lm_model) == (body, mlx_lm_model)
    bare = SimpleNamespace(layers=[1])
    assert decoder_parts(bare) == (bare, bare)


def test_text_config_prefers_the_decoder_args_over_a_wrapper_config():
    """Flash-Next's lm.config is the model config (the decoder keys sit under text_config), lm.args the text config: the
    MoE probe must see num_experts."""
    from types import SimpleNamespace

    args = SimpleNamespace(hidden_size=8, num_experts=4)
    wrapper = SimpleNamespace(text_config=args, model_type="x")
    lm = SimpleNamespace(args=args, config=wrapper)
    assert plan_build.text_config(lm)["num_experts"] == 4
    only_wrapper = SimpleNamespace(args=None, config=wrapper)
    assert plan_build.text_config(only_wrapper)["num_experts"] == 4
    assert plan_build.text_config(SimpleNamespace()) == {}
