"""Shared helpers of test_apc_manager_e2e.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")


from yunshu_engine.batch_runner import RunStats  # noqa: E402


class _Stop:
    def __init__(self):
        self.eos = set()

    def add_eos_token_ids(self, ids):
        self.eos |= set(ids or [])

    def __call__(self, token):
        return int(token) in self.eos


def _processor():
    return SimpleNamespace(tokenizer=SimpleNamespace(stopping_criteria=_Stop()))


@pytest.fixture(scope="module", params=[mx.bfloat16, mx.float32])
def model(request):
    from yunshu_engine.utils.hardware import is_paravirtual_metal

    if request.param == mx.bfloat16 and is_paravirtual_metal():
        pytest.skip(
            "Apple Paravirtual air64 stock BF16 prefill is span-dependent; "
            "serving disables APC there (FP32 cache roundtrips remain tested)"
        )
    from mlx_vlm.models.qwen3_5.config import TextConfig
    from mlx_vlm.models.qwen3_5.language import LanguageModel

    cfg = dict(
        model_type="qwen3_5",
        hidden_size=256,
        intermediate_size=512,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_hidden_layers=4,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=1024,
        num_key_value_heads=1,
        max_position_embeddings=4096,
        head_dim=256,
        tie_word_embeddings=False,
    )
    mx.random.seed(3)
    lm = LanguageModel(
        TextConfig(**cfg),
        SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=2),
            image_token_id=1020,
            video_token_id=1021,
            vision_start_token_id=1022,
        ),
    )
    lm.set_dtype(request.param)
    # Serving calls eval(): training uses a chunked parallel GDN scan whose
    # BF16 arithmetic is not checkpoint-span invariant on every Apple GPU.
    lm.eval()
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


def _run(runner, ids):
    stats = RunStats()
    out = list(runner.iter_tokens(ids, max_tokens=6, stats=stats, allow_draft=False))
    return out, stats
