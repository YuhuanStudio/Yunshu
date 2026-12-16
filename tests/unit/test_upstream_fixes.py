"""upstream_fixes: three mlx-vlm text classes behave like the text library (the reference), each test failing without its fix.

The sweep (tests/unit/test_text_family_sweep.py, 11-28) found the first differing op of gemma3 (a shipped untied head overwritten), qwen3_next
(q / k L2-norm eps) and minicpm3 (token embeddings unscaled); the text library's class is the oracle here."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")
pytest.importorskip("mlx_lm")

from yunshu_engine import upstream_fixes  # noqa: E402
from yunshu_engine.kernels import install_registry  # noqa: E402


@pytest.fixture(autouse=True)
def _pristine_upstream_classes():
    # Engine loads install these patches process-wide and never uninstall them (engine_load
    # calls upstream_fixes.install_for at load; nothing reverses it at unload), so on a shared
    # xdist worker any earlier serving test leaves the classes patched: this file's qk_norm test
    # then measured before=0.0 ("the unpatched class no longer differs") and the registry test
    # saw install() return [] — full-suite tip-gate runs 2-5 of 12-16, exposed by the loadgroup
    # scheduling that moved engine-loading tests next to this file. This file measures
    # patched-vs-unpatched, so it must establish the unpatched state itself; every test here
    # uninstalls what it installs (the fixed fixture or inline), leaving the worker clean.
    upstream_fixes.uninstall()
    yield


@pytest.fixture
def fixed():
    upstream_fixes.install()
    yield
    upstream_fixes.uninstall()


def test_gemma3_keeps_a_shipped_head_and_ties_a_missing_one(fixed):
    from mlx_vlm.models.gemma3.language import LanguageModel

    embed, head = mx.ones((4, 2)), mx.full((4, 2), 3.0)
    keep = LanguageModel.sanitize(
        None,
        {
            "language_model.model.embed_tokens.weight": embed,
            "language_model.lm_head.weight": head,
        },
    )
    assert mx.array_equal(keep["language_model.lm_head.weight"], head)
    tied = LanguageModel.sanitize(
        None, {"language_model.model.embed_tokens.weight": embed}
    )
    assert mx.array_equal(tied["language_model.lm_head.weight"], embed)


def _gdn_config():
    return SimpleNamespace(
        hidden_size=32, linear_num_value_heads=2, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, rms_norm_eps=1e-6,
    )  # fmt: skip


def _gdn_pair():
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen3_next import Qwen3NextGatedDeltaNet as Lm
    from mlx_vlm.models.qwen3_next.language import Qwen3NextGatedDeltaNet as Vlm

    cfg = _gdn_config()
    mx.random.seed(3)
    lm, vlm = Lm(cfg), Vlm(cfg)
    mx.eval(lm.parameters())
    vlm.load_weights(list(tree_flatten(lm.parameters())))
    # small activations: the eps is a visible part of mean(x^2)
    x = mx.random.normal((1, 16, 32)) * 0.02
    return lm, vlm, x


def test_qwen3_next_qk_norm_eps_matches_the_reference():
    lm, vlm, x = _gdn_pair()
    want = lm(x)
    before = mx.abs(vlm(x) - want).max().item()
    upstream_fixes.install()
    try:
        after = mx.abs(vlm(x) - want).max().item()
    finally:
        upstream_fixes.uninstall()
    assert before > 1e-5, (
        "the unpatched class no longer differs: the upstream fix landed, drop this patch"
    )
    assert after < 1e-6, (before, after)


def test_minicpm3_scales_token_embeddings_like_embeddings(fixed):
    from mlx_vlm.models.minicpm3 import language as lang
    from mlx_vlm.models.minicpm3.config import ModelConfig

    cfg = ModelConfig(
        model_type="minicpm3", hidden_size=32, dim_model_base=16, num_hidden_layers=2, intermediate_size=64, num_attention_heads=2,
        rms_norm_eps=1e-6, vocab_size=64, q_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=8, kv_lora_rank=16, scale_depth=1.4,
        scale_emb=12.0, max_position_embeddings=128, rope_scaling={"original_max_position_embeddings": 64, "short_factor": [1.0] * 4, "long_factor": [1.0] * 4},
        num_key_value_heads=2,
    )  # fmt: skip
    mx.random.seed(1)
    model = lang.MiniCPM3Model(cfg)
    mx.eval(model.parameters())
    ids = mx.array([[1, 5, 9, 2, 7]])
    by_ids = model(ids)
    by_embeds = model(ids, inputs_embeds=model.embed_tokens(ids))
    assert mx.abs(by_ids - by_embeds).max().item() < 1e-5


def test_the_fixes_are_registered_and_undone():
    assert "upstream_fixes" in install_registry.names()
    from mlx_vlm.models.gemma3.language import LanguageModel

    orig = LanguageModel.sanitize
    assert upstream_fixes.install() == [
        "gemma3",
        "qwen3_next",
        "kimi_linear",
        "lfm2_moe",
        "minicpm3",
    ]
    assert LanguageModel.sanitize is not orig
    assert upstream_fixes.install() == []  # idempotent
    upstream_fixes.uninstall()
    assert LanguageModel.sanitize is orig


def test_kimi_linear_qk_norm_eps_matches_the_reference():
    from mlx.utils import tree_flatten
    from mlx_lm.models.kimi_linear import KimiDeltaAttention as Lm
    from mlx_vlm.models.kimi_linear.language import KimiDeltaAttention as Vlm

    cfg = SimpleNamespace(
        hidden_size=32, linear_attn_config={"kda_layers": [1], "num_heads": 2, "head_dim": 16, "short_conv_kernel_size": 4}, rms_norm_eps=1e-5,
    )  # fmt: skip
    mx.random.seed(4)
    lm, vlm = Lm(cfg, 0), Vlm(cfg, 0)
    mx.eval(lm.parameters())
    vlm.load_weights(list(tree_flatten(lm.parameters())))
    x = mx.random.normal((1, 12, 32)) * 0.02
    want = lm(x)
    before = mx.abs(vlm(x) - want).max().item()
    upstream_fixes.install()
    try:
        after = mx.abs(vlm(x) - want).max().item()
    finally:
        upstream_fixes.uninstall()
    assert before > 1e-6, (
        "the unpatched class no longer differs: the upstream fix landed, drop this patch"
    )
    assert after < 1e-6, (before, after)


def test_lfm2_moe_routing_matches_the_reference():
    from mlx.utils import tree_flatten
    from mlx_lm.models.lfm2_moe import Lfm2MoeSparseMoeBlock as Lm
    from mlx_vlm.models.lfm2.language import Lfm2MoeSparseMoeBlock as Vlm

    cfg = SimpleNamespace(
        hidden_size=32, moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2, norm_topk_prob=True, use_expert_bias=True,
        routed_scaling_factor=2.5,
    )  # fmt: skip
    mx.random.seed(6)
    lm = Lm(cfg)
    lm.expert_bias = mx.array([0.3, -0.2, 0.5, 0.0])
    mx.eval(lm.parameters())
    x = mx.random.normal((1, 8, 32))
    want = lm(x)
    upstream_fixes.install()
    try:
        vlm = Vlm(cfg)
        vlm.load_weights(list(tree_flatten(lm.parameters())))
        after = mx.abs(vlm(x) - want).max().item()
    finally:
        upstream_fixes.uninstall()
    unpatched = Vlm(cfg)
    unpatched.load_weights(list(tree_flatten(lm.parameters())))
    before = mx.abs(unpatched(x) - want).max().item()
    assert before > 1e-3, (
        "the unpatched class no longer differs: the upstream fix landed, drop this patch"
    )
    assert after < 1e-5, (before, after)
