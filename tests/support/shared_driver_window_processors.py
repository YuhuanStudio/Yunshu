"""Shared helpers of test_driver_window_processors.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from mlx_lm.sample_utils import make_logits_processors  # noqa: E402

from yunshu_engine import batch_runner as vbr  # noqa: E402
from yunshu_engine.text_logit_processors import GeneratedTokenPenalty  # noqa: E402

V = 64

PROMPT = [
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
]

EOS = [2]


def _rep():
    return make_logits_processors(repetition_context_size=20, repetition_penalty=1.3)


def _mask(**kw):
    return vbr.TokenMaskProcessor(eos_ids=EOS, **kw)


SETS = {
    "repetition": lambda: _rep(),
    "min_tokens": lambda: [_mask(min_tokens=6)],
    "top_n_sigma": lambda: [_mask(top_n_sigma=0.8)],
    "ban+min_tokens": lambda: [_mask(suppress=[1, 3], min_tokens=6)],
    "bias+rep": lambda: [vbr.LogitBiasProcessor({4: 2.0, 9: -3.0}), *_rep()],
    "penalty+rep": lambda: [GeneratedTokenPenalty(0.3, 0.7), *_rep()],
    "all": lambda: [
        vbr.LogitBiasProcessor({4: 2.0}),
        *_rep(),
        GeneratedTokenPenalty(0.2, 0.9),
        _mask(suppress=[1], min_tokens=6, top_n_sigma=1.2),
    ],
}
