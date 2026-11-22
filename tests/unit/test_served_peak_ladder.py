import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "served_peak_ladder",
    Path(__file__).resolve().parents[2] / "scripts/research/served_peak_ladder.py",
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_estimate_line_is_parsed():
    msg = "Memory admission: 8201-token prompt (+8 max) estimated 1.58 GiB, free under the working set 90 GiB"
    assert mod.parse_estimate(msg) == 1.58
    assert mod.parse_estimate("other") is None


def test_sdpa_calls_are_bucketed_by_rows_kv_and_mask_kind():
    st = {}
    mod.note_sdpa(st, 512, 20000, mod.mask_kind("causal"), 100)
    mod.note_sdpa(st, 512, 21000, mod.mask_kind("causal"), 300)
    mod.note_sdpa(st, 512, 20000, mod.mask_kind(object()), 5)
    assert st == {"q512/kv16K/causal": (2, 300), "q512/kv16K/array": (1, 5)}


def test_prompts_of_different_seeds_share_no_prefix():
    a, b = mod.make_prompt(200, 0), mod.make_prompt(200, 1)
    assert a[:20] != b[:20]
