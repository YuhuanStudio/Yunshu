"""yunshu-verify ab controls: A/A passes, injected slowdowns and a flipped token are caught, strict logprob rules hold.

Pure functions only (no GPU, no sleeps). Ported from the deleted yv tests test_yv_controls.py (AA null and injected decode and
TTFT calibration), test_yv_identity_logprobs.py (strict logprobs, drift, fail-closed on an identity mismatch), test_yv_free_port.py
(busy port skipped), test_yv_kld.py (kld applicability and the capture job's candidate interpreter), test_yv_suite_coverage.py and
test_yv_verify.py (the per-change suites never run the counted MMLU stage). Noise is drawn to match the rep-to-rep spread measured on
real verify runs (median abs deviation: TTFT ~0.45 %, decode tok/s ~1.2 %).
"""

from __future__ import annotations

import hashlib
import json
import random
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from tests.support.harness_path import use_harness

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
use_harness()

from yunshu_verify import ab, abkld, target  # noqa: E402

CT = 2048  # decode tokens per rep
ROUNDS = 490  # 2048 tokens at ~4.2 tokens per 50 ms round
PHASES = 3  # cold, warm, turn2
REPS = 3
TTFT_SIGMA = 0.007  # lognormal rep-to-rep spread of TTFT
DECODE_SIGMA = 0.012  # lognormal rep-to-rep spread of per-round time
TOL = 2.0  # the default speed tolerance (percent)
CTX = 32768
KIND = "prose"
PHASE_NAMES = ("cold", "warm", "turn2")


# -- speed controls ---------------------------------------------------------------------------------------------------------
def _samples(seed, round_extra_ms=0.0, ttft_extra_s=0.0):
    """Per-round (ttft_s, tok/s) of one arm: REPS reps x PHASES phases, the same draw order for every arm."""
    ttft, tps = [], []
    for i in range(REPS):
        rng = random.Random(f"{seed}-{i}")
        for _ in range(PHASES):
            ttft.append(1.0 * rng.lognormvariate(0, TTFT_SIGMA) + ttft_extra_s)
            round_s = (
                (50.0 + round_extra_ms) / 1000.0 * rng.lognormvariate(0, DECODE_SIGMA)
            )
            tps.append(CT / (ROUNDS * round_s))
    return ttft, tps


def _series(base_seed, cand_seed, **cand_kw):
    b_ttft, b_tps = _samples(base_seed)
    c_ttft, c_tps = _samples(cand_seed, **cand_kw)
    return {
        "cold_ttft_s": {"base": b_ttft, "cand": c_ttft, "unit": "s"},
        "decode_tps": {"base": b_tps, "cand": c_tps, "unit": "tok/s"},
    }


def _speed(series):
    """The default speed rule: one pass, and on a regression a robust confirmation of every metric."""
    sp = ab.speed_compare(series, TOL)
    if sp["regressions"]:
        sp = ab.speed_compare(series, TOL, robust_keys=list(series))
    return sp


def _cell(sp, name):
    return next(c for c in sp["cells"] if c["metric"] == name)


def test_aa_same_distribution_passes():
    sp = _speed(_series("aa-b", "aa-c"))
    assert sp["ok"], sp["regressions"]
    for c in sp["cells"]:
        assert c["verdict"] == "neutral", c
        assert c["limit_pct"] >= c["noise_pct"]


def test_injected_decode_slowdown_fails_with_delta_near_injection():
    # +3 ms per decode round on 50 ms rounds: 53/50 more time per token, tok/s -5.66 %
    sp = _speed(_series("sl-b", "sl-c", round_extra_ms=3.0))
    assert not sp["ok"]
    dec = _cell(sp, "decode_tps")
    assert dec["verdict"] == "regression", dec
    injected = 100.0 * (50.0 / 53.0 - 1.0)
    assert abs(dec["delta_pct"] - injected) <= 0.2 * abs(injected), dec


def test_injected_ttft_slowdown_fails_with_delta_near_injection():
    # +50 ms on a 1.0 s first token: +5 %
    sp = _speed(_series("tt-b", "tt-c", ttft_extra_s=0.05))
    assert not sp["ok"]
    t = _cell(sp, "cold_ttft_s")
    assert t["verdict"] == "regression", t
    assert abs(t["delta_pct"] - 5.0) <= 1.0, t


def test_engaged_spec_mode_without_a_runner_line_is_none():
    assert ab.engaged_spec_mode("no runner line here\n") is None


def test_per_change_suites_never_run_the_counted_mmlu_stage():
    """User 10-28/10-30: a change is judged by identity / KLD / golden; MMLU-Pro is release-only."""
    release_only = {"full", "quality", "quality-think"}
    for name, stages in ab.SUITES.items():
        if name not in release_only:
            assert "quality" not in stages, name
    for name in ("quick", "prefill", "scheduler"):
        assert "kld" in ab.SUITES[name]


# -- identity controls ------------------------------------------------------------------------------------------------------
def _sha(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:16]


def _tokens(seed, n=2048):
    rng = random.Random(seed)
    return [rng.randrange(1000) for _ in range(n)]


def _cap(tokens, lps=None):
    return {
        "digest": _sha(tokens),
        "n": len(tokens),
        "prompt_tokens": 8237,
        "tokens": list(tokens),
        "logprobs": [-0.5] * len(tokens) if lps is None else list(lps),
    }


def _capture(tokens, lps=None):
    return {f"{CTX}/{KIND}@{p}": _cap(tokens, lps) for p in PHASE_NAMES}


def test_identity_of_equal_captures_passes():
    toks = _tokens(7)
    r = ab.compare_digests(_capture(toks), _capture(toks), strict=True)
    assert r["ok"] and r["compared"] == 3 and r["max_abs_dlp"] == 0.0


def test_single_flipped_token_fails_identity_and_names_its_cell():
    toks = _tokens(7)
    flipped = list(toks)
    flipped[20] = (flipped[20] + 1) % 1000  # one token id, cold cell only
    base = _capture(toks)
    cand = _capture(toks)
    cand[f"{CTX}/{KIND}@cold"] = _cap(flipped)
    r = ab.compare_digests(base, cand, strict=False)
    assert not r["ok"]
    bad = [m for m in r["mismatches"] if "tokens differ" in m]
    assert len(bad) == 1 and "@cold" in bad[0] and "position 20" in bad[0], r[
        "mismatches"
    ]


def test_spec_on_off_logprob_difference_of_1e4_fails_strict():
    base = _capture(_tokens(3), lps=[-0.1, -0.2])
    cand = _capture(_tokens(3), lps=[-0.1, -0.2001])
    r = ab.compare_digests(base, cand, strict=True)
    assert not r["ok"]
    assert any("logprobs differ" in m for m in r["mismatches"])
    assert r["max_abs_dlp"] > 9e-5


def test_base_vs_cand_logprob_difference_is_drift_not_failure():
    base = _capture(_tokens(3), lps=[-0.1, -0.2])
    cand = _capture(_tokens(3), lps=[-0.1, -0.2001])
    r = ab.compare_digests(base, cand, strict=False)
    assert r["ok"] and r["mismatches"] == []
    assert r["drift"] and r["drift"][0]["max_abs_dlp"] > 9e-5


# -- applicability and capture job ------------------------------------------------------------------------------------------
def _gemma_dir(tmp_path):
    """A config the capture cannot place: no model_type (every named family, gemma4 and dense qwen2 included, is the generic layer's)."""
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["Gemma4ForConditionalGeneration"]})
    )
    return tmp_path


def test_kld_is_not_applicable_to_a_family_without_prefill_hooks(tmp_path):
    reason = abkld.applicable(str(_gemma_dir(tmp_path)), decode=False)
    assert reason and "no hooks" in reason
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    assert (
        abkld.applicable(str(tmp_path), decode=False) is None
    )  # a dense text model has prefill hooks (generic layer)
    _gemma_dir(tmp_path)
    # decode capture is architecture-free (teacher-forced steps through the decode taps)
    assert abkld.applicable(str(tmp_path), decode=True) is None


def test_kld_applicability_runs_on_a_plain_interpreter(tmp_path):
    """yv ran on a plain interpreter (no venv site-packages): the family check must not need the engine's dependencies."""
    _gemma_dir(tmp_path)
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'python')!r})\n"
        "from yunshu_verify import abkld\n"
        f"print(abkld.applicable({str(tmp_path)!r}, False))\n"
    )
    out = subprocess.run(
        [sys.executable, "-S", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert "no hooks" in out.stdout


def test_kld_capture_job_serves_the_candidate_interpreter(tmp_path):
    arm = SimpleNamespace(path=tmp_path, python="/candidate/bin/python", key="cand")
    runner = SimpleNamespace(queue_tree=lambda: tmp_path, model_dir=tmp_path)
    argv = abkld.capture_argv(runner, "cand", arm, {}, tmp_path, "0/1", 0)
    assert "kldcap.capture" in argv
    assert argv[argv.index("--python") + 1] == "/candidate/bin/python"
    assert argv[-2:] == ["--out", "{out}"]


# -- ports ------------------------------------------------------------------------------------------------------------------
def _held():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    return s, s.getsockname()[1]


def test_busy_port_is_skipped_by_the_target_and_by_the_research_pool():
    import memory_ab  # noqa: PLC0415 - scripts/research, survives the yv deletion

    held, port = _held()
    try:
        got = memory_ab.free_port(first=port, last=port)
        assert got != port
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", got))  # really free
        assert target.free_port(skip=frozenset({port})) != port
    finally:
        held.close()
