"""Shared helpers of test_driver_plain_rows.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from mlx_lm.sample_utils import make_logits_processors  # noqa: E402

from yunshu_engine import batch_runner as vbr  # noqa: E402
from yunshu_engine.text_logit_processors import GeneratedTokenPenalty  # noqa: E402


def _processors():
    mask = vbr.TokenMaskProcessor
    return {
        "none": [],
        "custom": [vbr.CustomLogitsProcessor(lambda tokens, logits: logits)],
        "static_ban": [mask(suppress=[1], eos_ids=[2])],
        "ignore_eos": [mask(eos_ids=[2], ignore_eos=True)],
        "logit_bias": [vbr.LogitBiasProcessor({3: 1.0})],
        "ban+bias": [mask(suppress=[1]), vbr.LogitBiasProcessor({3: 1.0})],
        "presence_penalty": [GeneratedTokenPenalty(0.0, 1.5)],
        "penalty+ban": [mask(suppress=[1]), GeneratedTokenPenalty(0.5, 0.5)],
        "penalty+bias": [vbr.LogitBiasProcessor({3: 1.0}), GeneratedTokenPenalty(0, 1)],
        "min_tokens": [mask(eos_ids=[2], min_tokens=5)],
        "top_n_sigma": [mask(top_n_sigma=1.0)],
        "repetition_penalty": make_logits_processors(
            repetition_context_size=20, repetition_penalty=1.1
        ),
        "bias+repetition": [
            vbr.LogitBiasProcessor({3: 1.0}),
            *make_logits_processors(repetition_context_size=20, repetition_penalty=1.1),
        ],
    }
