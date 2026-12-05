"""A structural attention block computes projections + rope (+ q_norm / k_norm before it) + attention. An attention module with any other stage
must keep the model's own forward: binding it silently skips the stage (Hunyuan-v1 norms the heads after rope under other names; the census
reference cell showed a 33% layer-0 difference against mlx-lm)."""

import pytest

nn = pytest.importorskip("mlx.nn")

from yunshu_engine.arch.plan_probes.attention import attention_kind  # noqa: E402


class _Attn(nn.Module):
    def __init__(self, extra=None, own_param=False):
        super().__init__()
        self.n_heads = 4
        self.q_proj = nn.Linear(8, 8, bias=False)
        self.k_proj = nn.Linear(8, 8, bias=False)
        self.v_proj = nn.Linear(8, 8, bias=False)
        self.o_proj = nn.Linear(8, 8, bias=False)
        self.rope = nn.RoPE(4)
        for name in extra or ():
            setattr(self, name, nn.RMSNorm(2))
        if own_param:
            import mlx.core as mx

            self.temperature = mx.ones((4,))


def test_a_plain_module_stays_plain_and_a_qk_norm_module_stays_qk_norm():
    assert attention_kind(_Attn(), {}, 0).kind == "plain_gqa"
    assert attention_kind(_Attn(["q_norm", "k_norm"]), {}, 0).kind == "qk_norm_gqa"


@pytest.mark.parametrize(
    "extra", [["q_norm", "k_norm", "attn_gate"], ["post_rope_scale"]]
)
def test_an_extra_sub_module_keeps_the_models_own_forward(extra):
    choice = attention_kind(_Attn(extra), {}, 0)
    assert choice.kind == "other"
    assert extra[-1] in choice.unsupported or extra[0] in choice.unsupported


def test_a_stage_the_staged_block_computes_is_its_own_kind():
    for extra in (
        ["query_layernorm", "key_layernorm"],
        ["gate_proj"],
        ["g_proj"],
        ["attn_sub_norm"],
        ["q_norm", "k_norm", "v_norm"],
    ):
        assert attention_kind(_Attn(extra), {}, 0).kind == "staged_gqa", extra


def test_an_extra_parameter_keeps_the_models_own_forward():
    choice = attention_kind(_Attn(own_param=True), {}, 0)
    assert choice.kind == "other" and "temperature" in choice.unsupported


def test_config_dicts_and_the_sparse_indexer_are_not_skipped_stages():
    att = _Attn()
    att.rope_scaling = {"type": "default", "mrope_section": [1, 1, 2]}
    att.indexer = nn.Linear(8, 4, bias=False)
    assert attention_kind(att, {}, 0).kind == "plain_gqa"
