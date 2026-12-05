"""gemma-3 layout: mlx-lm gemma3_text args carry sliding_window=512 and sliding_window_pattern=6 but no layer_types; the module
decides per layer (``is_sliding``). The probe reads the module, so the global layers are not windowed."""

from types import SimpleNamespace

from yunshu_engine.arch.plan_probes.attention import attention_kind

_CFG = {"sliding_window": 512, "sliding_window_pattern": 6}


def _layer(index: int, pattern: int = 6):
    return SimpleNamespace(
        q_proj=object(),
        k_proj=object(),
        v_proj=object(),
        o_proj=object(),
        q_norm=object(),
        k_norm=object(),
        rope=object(),
        is_sliding=(index + 1) % pattern != 0,
    )


def test_gemma3_global_layers_are_not_sliding_window():
    kinds = [attention_kind(_layer(i), _CFG, i).kind for i in range(12)]
    assert kinds == ["sliding_window_attention"] * 5 + ["qk_norm_gqa"] + [
        "sliding_window_attention"
    ] * 5 + ["qk_norm_gqa"]


def test_a_module_without_is_sliding_still_follows_the_config_window():
    plain = SimpleNamespace(q_proj=1, k_proj=1, v_proj=1, o_proj=1, rope=1)
    assert (
        attention_kind(plain, {"sliding_window": 128}, 0).kind
        == "sliding_window_attention"
    )
