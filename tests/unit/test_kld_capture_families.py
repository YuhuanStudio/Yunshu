"""The prefill capture census (scripts/kldcap/family_census.py): the family list and the judgement of one family's probe. The walk itself is a script of short gpuq jobs
(``python -m kldcap.family_census``): the unit suite sandboxes subprocesses and the gpuq directory, and on the CPU device dsv4 and inkling2 did not finish in 10 minutes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from kldcap import family_census  # noqa: E402

from yunshu_verify import tinyckpt  # noqa: E402


def probe_line(window: bool, positions: int, tokens: int = 151) -> str:
    return json.dumps(
        {
            "arch": "generic",
            "prompt_tokens": tokens,
            "window": window,
            "positions": positions,
            "files": [],
        }
    )


def test_the_census_lists_the_inkling_family():
    assert "inkling2" in tinyckpt.arch_names()


def test_a_family_passes_only_with_a_window_of_one_row_per_position():
    ok, got = family_census.judge(
        "noise\n" + probe_line(True, 151) + "\ngpuq: done\n", 0
    )
    assert ok and got["window"]
    # the Inkling failure: no window written
    assert not family_census.judge(probe_line(False, 0), 0)[0]
    # a window that lost positions
    assert not family_census.judge(probe_line(True, 40), 0)[0]
    ok, why = family_census.judge("Traceback ...", 1)
    assert not ok and "no result (rc 1)" in why


def test_the_probe_result_is_read_from_the_log_the_gpuq_status_line_names(tmp_path):
    """`gpuq run` prints only `<job>: done rc=0 ... log=PATH`; the first census run read that line and called every family 'no result'."""
    log = tmp_path / "job.log"
    log.write_text("INFO noise\n" + probe_line(True, 151) + "\ngpuq: done\n")
    ok, got = family_census.judge(
        f"job: done rc=0 device=m5 missing_outputs=[] log={log}\n", 0
    )
    assert ok and got["positions"] == 151
    assert not family_census.judge("job: done rc=0 log=/nonexistent/x.log\n", 0)[0]


def test_reference_attention_hook_takes_the_official_release_heads():
    """First real kld_ref run on Qwen4-35B-A3B: 'ref not engaged' because the hook only took 24 query heads (the release has 16)."""
    import mlx.core as mx
    from scripts.kldcap import capture

    kw = {"causal": True, "block_size": 4}
    keys = mx.zeros((1, 2, 8, 256))
    bi = mx.zeros((1, 8, 512), dtype=mx.int32)
    for heads, ok in ((16, True), (24, True), (20, False), (12, False)):
        q = mx.zeros((1, heads, 8, 256))
        assert capture._eligible(q, keys, keys, bi, kw) is ok


def test_capture_reads_the_tokenizer_the_engine_reads(tmp_path, monkeypatch):
    import json

    from scripts.kldcap import capture

    (tmp_path / "config.json").write_text(
        json.dumps(
            {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}
        )
    )
    seen = {}

    class Hooks:
        def before_load(self, config):
            seen["config"] = config

        def tokenizer_dir(self, path):
            return "/frontend"

    monkeypatch.setattr(
        "yunshu_engine.arch.registry.load_hooks", lambda config: Hooks()
    )
    assert capture.tokenizer_dir(str(tmp_path)) == "/frontend"
    assert seen["config"]["model_type"] == "qwen4_moe"
