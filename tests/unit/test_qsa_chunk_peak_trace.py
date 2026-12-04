from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "qsa_chunk_peak_trace",
    Path(__file__).parents[2] / "scripts/research/qsa_chunk_peak_trace.py",
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_summarize_keeps_the_largest_peak_per_piece_in_bytes_per_context_token():
    gib = 1 << 30
    rows = [
        {"name": "a", "peak_over_start": gib},
        {"name": "a", "peak_over_start": 3 * gib},
        {"name": "b", "peak_over_start": gib // 2},
    ]
    out = m.summarize(rows, gib)  # context of 2**30 tokens: GiB == bytes per token
    assert (
        out[0]["name"] == "a" and out[0]["calls"] == 2 and out[0]["max_peak_gib"] == 3.0
    )
    assert out[0]["bytes_per_context_token"] == 3.0 and out[1]["name"] == "b"
