"""Shared helpers of test_apc_warm.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")


# ── end to end on a tiny hybrid Qwen3.5: WARM / SSD restores equal a HOT hit ──
def _tiny_model():
    from mlx_vlm.models.qwen3_5.config import TextConfig
    from mlx_vlm.models.qwen3_5.language import LanguageModel

    cfg = dict(
        model_type="qwen3_5", hidden_size=256, intermediate_size=512,
        linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=64,
        linear_value_head_dim=64, linear_conv_kernel_dim=4, num_hidden_layers=4,
        num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=1024, num_key_value_heads=1,
        max_position_embeddings=4096, head_dim=256, tie_word_embeddings=False,
    )  # fmt: skip
    mx.random.seed(3)
    lm = LanguageModel(
        TextConfig(**cfg),
        SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=2),
            image_token_id=1020, video_token_id=1021, vision_start_token_id=1022,
        ),
    )  # fmt: skip
    lm.set_dtype(mx.bfloat16)
    mx.eval(lm.parameters())

    class Embeds:
        def __init__(self, e):
            self.e = e

        def to_dict(self):
            return {"inputs_embeds": self.e}

    return SimpleNamespace(
        language_model=lm,
        config=SimpleNamespace(image_token_index=None),
        get_input_embeddings=lambda ids, pv, mask=None, **kw: Embeds(
            lm.model.embed_tokens(ids)
        ),
    )
