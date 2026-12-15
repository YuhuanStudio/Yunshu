from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "shared_prefix_conc",
    Path(__file__).parents[2] / "scripts/research/shared_prefix_conc.py",
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def _s(ttft, rate, cached=1000, prompt=1010, tokens=48):
    return {
        "ttft_ms": ttft,
        "decode_tok_s": rate,
        "cached_tokens": cached,
        "prompt_tokens": prompt,
        "tokens": tokens,
    }


def test_summarize_sums_median_and_wall():
    out = m.summarize([_s(100, 20), _s(300, 30), _s(200, 10)], 5.0, 11.0)
    assert out["sum_dec"] == 60.0
    assert out["prompt_ms_median"] == 200 and out["prompt_ms_max"] == 300
    assert out["wall_agg"] == round(144 / 6.0, 2)
    assert out["cold_rows"] == []


def test_summarize_flags_cold_rows():
    out = m.summarize([_s(100, 20), _s(900, 5, cached=0)], 0.0, 4.0)
    assert out["cold_rows"] == [1]


def test_build_prompts_share_prefix_and_differ():
    ps = m.build_prompts("PREFIX", 3, "n1")
    assert all(p.startswith("PREFIX") for p in ps) and len(set(ps)) == 3
