from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import head_transient_probe as probe  # noqa: E402
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402


def test_probe_variants_cover_the_serving_and_batched_forms_and_peak_growth_runs_them():
    emb = nn.Embedding(4096, 256)
    emb.set_dtype(mx.bfloat16)
    mx.eval(emb.parameters())
    x = mx.ones((2, 256), dtype=mx.bfloat16)
    v = probe.variants(emb, x)
    assert set(v) == {"per_row_concat", "batched", "batched_f32_in"}
    ran = []
    assert isinstance(
        probe.peak_growth(lambda: ran.append(1) or mx.ones((4,))), int
    ) and ran == [1]
