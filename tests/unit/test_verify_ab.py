"""`yunshu-verify ab` with a fake queue: the statistics, the capture comparison, the retry and the fail-closed paths.

Each test plays the worker through a scripted ``FakeGq`` (it writes the events the arm sessions would), so no model or GPU is
involved. Negative controls: a noisy pair is INCONCLUSIVE, a real regression FAILs, a digest mismatch FAILs, a contended round is
rerun (and rejected for good when it stays contended), a missing capture is INFRA, and an unported stage is refused.
"""
# ruff: noqa: F811

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from tests.support.verify_ab_support import (  # noqa: F401,F811
    BASE_SCRIPT,
    PROBE_OK,
    FakeGq,
    args,
    digest_capture,
    metrics,
    repo,
    run_ab,
    spec_for,
    stage,
)
from yunshu_verify import ab, abplan, abrun  # noqa: E402
from yunshu_verify.abstages import ExtraStages  # noqa: E402


# -- statistics -------------------------------------------------------------------------------------------------------------
def test_compare_metric_regression_improvement_neutral():
    reg = ab.compare_metric(
        "decode_tps", [80, 80.4, 79.8], [72, 72.5, 71.9], higher=True, time_metric=False
    )
    assert reg["verdict"] == "regression" and reg["delta_pct"] < -8
    imp = ab.compare_metric(
        "decode_tps", [80, 80.4, 79.8], [86, 86.2, 85.9], higher=True, time_metric=False
    )
    assert imp["verdict"] == "improvement"
    neu = ab.compare_metric(
        "decode_tps",
        [80, 80.4, 79.8],
        [80.6, 80.1, 80.2],
        higher=True,
        time_metric=False,
    )
    assert neu["verdict"] == "neutral"


def test_time_metric_under_5ms_is_jitter_not_regression():
    r = ab.compare_metric(
        "ttft_warm_s",
        [0.008, 0.008, 0.008],
        [0.011, 0.011, 0.011],
        higher=False,
        time_metric=True,
    )
    assert r["verdict"] == "neutral"  # +37 % of 8 ms is timer jitter


def test_one_stalled_round_does_not_make_a_regression():
    # two rounds equal, one stalled: the "all but one round agree" rule needs n-1 = 2 rounds worse
    r = ab.compare_metric(
        "decode_tps", [80, 80, 80], [80, 80, 60], higher=True, time_metric=False
    )
    assert r["verdict"] != "regression"


def test_noisy_cells_flags_noise_above_the_bound():
    series = {
        "decode_tps": {"unit": "tok/s", "base": [80, 80, 80], "cand": [88, 72, 80]}
    }
    sp = ab.speed_compare(series)
    assert ab.noisy_cells(sp["cells"], series)  # +-10 % noise > 5 %


def test_a_warm_ttft_cell_whose_spread_is_under_the_warm_floor_is_not_noisy():
    """b60 A/A (Flash-Next 32K): ttft_warm_s median 37 ms, rounds -7 / +16 / +28 / +3 % = 7 ms of spread, called noisy against the 5 ms
    jitter bound and the run INCONCLUSIVE. A warm TTFT is a cache restore measured in ms: the paired cells' 8 ms warm floor applies here too."""
    series = {
        "ttft_warm_s@32k": {
            "unit": "s",
            "base": [0.0367] * 4,
            "cand": [0.0341, 0.0427, 0.0469, 0.0378],
        }
    }
    sp = ab.speed_compare(series)
    assert not ab.noisy_cells(sp["cells"], series)
    cold = {
        "ttft_cold_s@32k": {
            "unit": "s",
            "base": [0.0367] * 4,
            "cand": [0.0341, 0.0427, 0.0469, 0.0378],
        }
    }
    # the 5 ms bound still holds for everything else
    assert ab.noisy_cells(ab.speed_compare(cold)["cells"], cold)


def test_missing_round_is_reported_missing():
    sp = ab.speed_compare({"x": {"unit": "s", "base": [1.0, 1.0], "cand": []}})
    assert sp["missing"] and not sp["ok"]


def test_digest_comparison_names_the_first_difference_and_prompt_token_change():
    a = {
        "p": {
            "digest": "d1",
            "n": 3,
            "prompt_tokens": 10,
            "tokens": ["a", "b", "c"],
            "logprobs": [-1.0, -2.0, -3.0],
        }
    }
    same = {"p": dict(a["p"])}
    assert ab.compare_digests(a, same, strict=True)["ok"]
    diff = {"p": {**a["p"], "digest": "d2", "tokens": ["a", "X", "c"]}}
    bad = ab.compare_digests(a, diff, strict=False)
    assert not bad["ok"] and "position 1" in bad["mismatches"][0]
    retok = {"p": {**a["p"], "prompt_tokens": 11}}
    assert (
        "prompt tokens differ"
        in ab.compare_digests(a, retok, strict=False)["mismatches"][0]
    )
    drift = {"p": {**a["p"], "logprobs": [-1.0, -2.0, -3.1]}}
    assert ab.compare_digests(a, drift, strict=False)[
        "ok"
    ]  # cross-version drift on equal tokens is information
    assert not ab.compare_digests(a, drift, strict=True)[
        "ok"
    ]  # spec on vs off must be bit-equal
    assert not ab.compare_digests({}, {}, strict=False)[
        "ok"
    ]  # nothing compared is not a pass


def test_engaged_spec_mode_reads_the_last_runner_line():
    log = "Batch runner: x draft=off\nBatch runner: y draft=mtp depth=2\n"
    assert ab.engaged_spec_mode(log) == "mtp"
    assert ab.engaged_spec_mode("nothing") is None


def test_engaged_spec_mode_reads_generic_layer_row_drafters():
    for mode in ("ngram", "head", "draftlm", "assistant"):
        log = f"Batch runner: apc=off draft={mode} block=default verify_kernels=off kv=bf16\n"
        assert ab.engaged_spec_mode(log) == mode
    assert ab.engaged_spec_mode("Batch runner: draft=assistantx") is None


def test_suites_refuse_unported_stages():
    assert ab.parse_suite("quick")[1] == [
        "smoke",
        "probe",
        "identity",
        "apc",
        "kld",
        "speed",
    ]
    assert ab.parse_suite("identity,speed")[1] == ["identity", "speed"]
    assert ab.parse_suite("long-speed")[1] == ["speed_long"]
    assert ab.parse_suite("ttft-long")[1] == ["speed_ttft_long"]
    assert ab.STAGES["speed_ttft_long"]["cells"] == (
        "ab_speed_ttft_long",
    )  # one cell of speed_long
    with pytest.raises(ValueError, match="not ported"):
        ab.parse_suite("websearch")
    with pytest.raises(ValueError):
        ab.parse_suite("nonsense")


def test_overall_exit_codes():
    p = {"name": "speed", "status": "PASS", "reasons": []}
    assert ab.overall([p], ["speed"]) == ("PASS", 0)
    assert ab.overall([{**p, "status": "FAIL"}], ["speed"]) == ("FAIL", 1)
    assert ab.overall([{**p, "status": "INCONCLUSIVE"}], ["speed"]) == (
        "INCONCLUSIVE",
        3,
    )
    assert ab.overall([{**p, "status": "INFRA"}], ["speed"]) == ("INFRA_ERROR", 2)
    assert ab.overall([], ["speed"]) == ("INCOMPLETE", 2)  # nothing ran is never a pass
    assert ab.overall([p], ["speed"], "boom") == ("INFRA_ERROR", 2)


def test_arm_plan_alternates_order_and_keeps_captures_in_round_zero():
    r0 = abrun.arm_plan(
        ["smoke", "probe", "identity", "apc", "kld", "speed_long"], 0, spec_off=True
    )
    assert [a["name"] for a in r0] == ["base", "cand", "candoff"]
    cand = next(a for a in r0 if a["name"] == "cand")
    assert cand["cells"] == [
        "ab_smoke",
        "ab_probe",
        "ab_identity",
        "apc_hit_equals_cold",
        "apc_restore_p6",
        "apc_restore_variant_refusal",
        "ab_kld",
        "ab_speed_ttft_long",
        "ab_speed_decode_long",
        "ab_speed_followup_long",
    ]
    assert next(a for a in r0 if a["name"] == "candoff")["only_if_cand_spec_on"]
    r1 = abrun.arm_plan(
        ["smoke", "probe", "identity", "apc", "kld", "speed_long"], 1, spec_off=True
    )
    assert [a["name"] for a in r1] == ["cand", "base"]
    assert all(c.startswith("ab_speed") for a in r1 for c in a["cells"])


# -- the run with a scripted queue ------------------------------------------------------------------------------------------


def speed_probes(name, cid, rnd):
    """The cell result's evidence of the gspec speed cell: per-prompt counters of the arm."""
    if cid == "ab_gspec_speed_decode":
        return {
            "spec": {
                p: spec_for(name, p) for p in ("copy_code", "copy_prose", "prose_free")
            }
        }
    return {}


def test_clean_pair_passes_and_lands_in_the_store(tmp_path, repo, monkeypatch):
    code, v, gq, rn = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics(80, 80.5, (0.01, -0.01, 0.0))},
    )
    assert code == 0 and v["overall"] == "PASS", v
    assert [s["status"] for s in v["stages"]] == ["PASS"] * 6
    assert len(gq.submits) == 3  # three rounds, one job each (not one per cell)
    assert [a["name"] for a in gq.submits[1]["spec"]["arms"]] == [
        "cand",
        "base",
    ]  # the order alternates
    import sqlite3

    db = sqlite3.connect(tmp_path / "res" / "index.sqlite")
    run = db.execute(
        "select tier, verdict, commit_sha from runs where run_id=?", (rn.run_id,)
    ).fetchall()
    assert {r[0] for r in run} == {"ab"} and "PASS" in {r[1] for r in run}
    variants = {
        r[0]
        for r in db.execute("select variant from cells where run_id=?", (rn.run_id,))
    }
    assert {"base.r0", "cand.r0", "cand.r2", "base-vs-cand"} <= variants
    assert (
        db.execute(
            "select count(*) from metrics where run_id=? and name like 'decode_tps_prose.%'",
            (rn.run_id,),
        ).fetchone()[0]
        >= 6
    )
    assert (rn.dir / "verdict.md").read_text().count("PERF_TREND block") == 1


def test_real_regression_fails_after_confirmation_rounds(tmp_path, repo, monkeypatch):
    code, v, gq, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics(80, 70, (0.003, -0.002, 0.001))},
    )
    sp = stage(v, "speed_long")
    assert code == 1 and sp["status"] == "FAIL", sp
    assert sp["numbers"]["confirmation"]["confirmed_verdict"] == "regression"
    assert len(gq.submits) == 3 + ab.CONFIRM_ROUNDS
    assert all(
        c.startswith("ab_speed_decode_long")
        for a in gq.submits[-1]["spec"]["arms"]
        for c in a["cells"]
    )  # only the regressing cell reruns


def test_stalled_round_regression_is_cleared_by_confirmation(
    tmp_path, repo, monkeypatch
):
    # rounds 0-2: cand looks 9 % slower in two of three rounds; the two extra rounds are clean -> neutral by the robust statistic
    def m(name, cid, rnd, n):
        if cid != "ab_speed_decode_long":
            return metrics()(name, cid, rnd, n)
        v = 80.0 if name == "base" else (72.0 if rnd in (0, 1) else 80.2)
        return [
            {
                "name": "decode_tps_prose",
                "value": v,
                "unit": "tok/s",
                "n": 2,
                "noise": 0.0,
            }
        ]

    code, v, gq, _ = run_ab(tmp_path, repo, monkeypatch, {**BASE_SCRIPT, "metrics": m})
    sp = stage(v, "speed_long")
    assert (
        sp["numbers"].get("confirmation", {}).get("confirmed_verdict") == "neutral"
    ), sp
    assert sp["status"] in ("PASS", "INCONCLUSIVE")  # never FAIL on a stalled round


def test_noisy_pair_is_inconclusive_not_pass(tmp_path, repo, monkeypatch):
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics(80, 80, (0.12, -0.12, 0.0))},
    )
    assert code == 3 and v["overall"] == "INCONCLUSIVE", v
    assert "noise" in stage(v, "speed_long")["reasons"][0]


def test_identity_mismatch_fails(tmp_path, repo, monkeypatch):
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture(drift=True), "metrics": metrics()},
    )
    assert code == 1 and stage(v, "identity")["status"] == "FAIL"
    assert "tokens differ at position 1" in stage(v, "identity")["reasons"][0]


def test_spec_on_off_mismatch_fails_and_off_arm_must_engage_off(
    tmp_path, repo, monkeypatch
):
    def cap(name, cid):
        out = digest_capture()(name, cid)
        if name == "candoff" and cid == "ab_identity":
            out["p"]["logprobs"] = [-1.0, -2.0, -3.0000001]
        return out

    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": cap, "metrics": metrics()},
        suite="identity",
    )
    assert (
        stage(v, "identity")["status"] == "FAIL"
        and "spec on != spec off" in stage(v, "identity")["reasons"][0]
    )
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"candoff": "mtp"}},
        suite="identity",
        label="t2",
    )
    assert "expected 'off'" in " ".join(stage(v, "identity")["reasons"])


def test_spec_off_arm_is_skipped_when_the_candidate_never_drafts(
    tmp_path, repo, monkeypatch
):
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"base": "off", "cand": "off"}},
        suite="identity",
    )
    assert code == 0 and "not applicable" in str(
        stage(v, "identity")["numbers"]["spec_on_vs_off"]
    )


def test_spec_off_env_clears_every_drafter_the_generic_layer_reads():
    env = {
        "YUNSHU_DRAFT_MODEL": "/d",
        "YUNSHU_GEMMA4_ASSISTANT": "/a",
        "YUNSHU_NGRAM_DEFAULT": "1",
        "YUNSHU_GENERIC_HEAD": "default",
        "YUNSHU_DRAFT": "mtp",
        "YUNSHU_KV_PRECISION": "int8",
    }
    out = abrun.spec_off_env(env)
    assert "YUNSHU_DRAFT_MODEL" not in out and "YUNSHU_GEMMA4_ASSISTANT" not in out
    assert out["YUNSHU_DRAFT"] == "off" and out["YUNSHU_GENERIC_HEAD"] == "off"
    assert out["YUNSHU_NGRAM_DEFAULT"] == "0" and out["YUNSHU_KV_PRECISION"] == "int8"


def test_candoff_arm_is_built_with_the_spec_off_env():
    fake = SimpleNamespace(
        env={"YUNSHU_DRAFT_MODEL": "/d"},
        cand_env={"YUNSHU_NGRAM_DEFAULT": "1"},
        base_env={},
        base=SimpleNamespace(path=Path("/b"), python="python3"),
        cand=SimpleNamespace(path=Path("/c"), python="python3"),
    )
    spec = abrun.Runner.arm_spec(fake, {"name": "candoff", "cells": []})
    assert "YUNSHU_DRAFT_MODEL" not in spec["env"]
    assert spec["env"]["YUNSHU_NGRAM_DEFAULT"] == "0"
    assert spec["env"]["YUNSHU_DRAFT"] == "off"


def test_declared_drafter_that_never_engages_fails_identity(
    tmp_path, repo, monkeypatch
):
    # cand env asks for n-gram drafting; the engine logs draft=off: spec on was never tested, so FAIL (not "not applicable")
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"base": "off", "cand": "off"}},
        suite="identity",
        cand_env=["YUNSHU_NGRAM_DEFAULT=1"],
    )
    st = stage(v, "identity")
    assert code == 1 and st["status"] == "FAIL"
    assert (
        "declares a drafter" in st["reasons"][0]
        and "YUNSHU_NGRAM_DEFAULT=1" in st["reasons"][0]
    )


def test_no_engaged_line_with_spec_off_is_inconclusive_not_not_applicable(
    tmp_path, repo, monkeypatch
):
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"base": None, "cand": None}},
        suite="identity",
    )
    st = stage(v, "identity")
    assert code == 3 and st["status"] == "INCONCLUSIVE"
    assert "no engaged speculative mode" in st["reasons"][0]


def test_a_mode_change_between_arms_is_refused(tmp_path, repo, monkeypatch):
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"base": "off", "cand": "mtp"}},
        suite="identity",
    )
    assert code == 1 and "--spec-mode-change-ok" in stage(v, "identity")["reasons"][0]


def test_missing_capture_is_infra_never_pass(tmp_path, repo, monkeypatch):
    script = {
        **BASE_SCRIPT,
        "status": {
            ("cand", "ab_identity"): ("NOT_RUN", ["arm session did not run: boom"])
        },
    }
    code, v, _, _ = run_ab(tmp_path, repo, monkeypatch, script, suite="identity")
    assert code == 2 and v["overall"] == "INFRA_ERROR", v


def test_cell_failure_in_an_arm_fails_the_stage(tmp_path, repo, monkeypatch):
    script = {
        **BASE_SCRIPT,
        "status": {
            ("cand", "apc_hit_equals_cold"): ("FAIL", ["repeat: tokens differ"])
        },
        "metrics": metrics(),
    }
    code, v, _, _ = run_ab(tmp_path, repo, monkeypatch, script)
    assert (
        code == 1
        and stage(v, "apc")["status"] == "FAIL"
        and "tokens differ" in stage(v, "apc")["reasons"][0]
    )


def test_contended_round_is_rerun_and_only_its_timing_cells(
    tmp_path, repo, monkeypatch
):
    code, v, gq, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics(80, 80.4, (0.01, -0.01, 0.0))},
        {"contended": {0}},
    )
    assert code == 0, v
    assert (
        len(gq.submits) == 4
    )  # round 0 attempt 1 (contended), its rerun, rounds 1 and 2
    rerun = gq.submits[1]["spec"]
    assert all(
        c.startswith("ab_speed") for a in rerun["arms"] for c in a["cells"]
    ) and "candoff" not in [a["name"] for a in rerun["arms"]]
    assert gq.submits[1]["kw"]["quiet"] is True


def test_paused_round_counts_as_untrusted_too(tmp_path, repo, monkeypatch):
    code, v, gq, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics(80, 80.4, (0.01, -0.01, 0.0))},
        {"paused": {1}},
    )
    assert code == 0 and len(gq.submits) == 4


def test_round_contended_on_every_attempt_is_inconclusive(tmp_path, repo, monkeypatch):
    code, v, gq, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics()},
        {"contended": set(range(0, 12))},
    )
    assert (
        code == 3
        and v["overall"] == "INCONCLUSIVE"
        and "timing not trusted" in " ".join(stage(v, "speed_long")["reasons"])
    )
    assert (
        stage(v, "identity")["status"] == "PASS"
    )  # a deterministic capture survives a contended job


def test_incomplete_job_is_rerun_whole_then_infra(tmp_path, repo, monkeypatch):
    code, v, gq, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics()},
        {"incomplete": set(range(0, 20))},
    )
    assert (
        code in (2, 3)
        and v["overall"] in ("INFRA_ERROR", "INCOMPLETE", "INCONCLUSIVE")
        and v["overall"] != "PASS"
    ), v


def test_resume_reuses_finished_rounds_and_a_changed_parameter_is_refused(
    tmp_path, repo, monkeypatch, capsys
):
    script = {**BASE_SCRIPT, "metrics": metrics(80, 80.4, (0.01, -0.01, 0.0))}
    code, v, gq, rn = run_ab(tmp_path, repo, monkeypatch, script)
    assert code == 0 and len(gq.submits) == 3
    code2, v2, gq2, _ = run_ab(tmp_path, repo, monkeypatch, script)
    assert (
        code2 == 0 and len(gq2.submits) == 0
    )  # same command: every round is reused from the state
    a = args(tmp_path, repo, base=str(repo), reps=4)
    assert (
        abrun.Runner(
            a, gq=FakeGq(script), log=lambda m: None, results=Path(a.results)
        ).run()
        == 2
    )
    assert "other parameters" in capsys.readouterr().err


def test_budget_exhausted_is_inconclusive(tmp_path, repo, monkeypatch):
    code, v, gq, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics()},
        budget_min=0.5,
    )
    assert (
        code == 3 and len(gq.submits) < 3 + ab.CONFIRM_ROUNDS
    )  # 60 s per fake job: the budget stops the queue


def test_unported_stage_exits_2(tmp_path, repo, monkeypatch, capsys):
    a = args(tmp_path, repo, base=str(repo), suite="websearch")
    assert (
        abrun.Runner(
            a, gq=FakeGq({}), log=lambda m: None, results=Path(a.results)
        ).run()
        == 2
    )
    assert "not ported" in capsys.readouterr().err


def test_kld_bounds_fail_a_shifted_distribution(tmp_path, repo, monkeypatch):
    def cap(name, cid):
        if cid == "ab_kld" and name == "cand":
            tl = [{"token_id": 1, "logprob": -2.5}, {"token_id": 2, "logprob": -0.1}]
            return {"w": [{"token_id": 2, "logprob": -0.1, "top_logprobs": tl}] * 5}
        return digest_capture()(name, cid)

    code, v, _, _ = run_ab(
        tmp_path, repo, monkeypatch, {"capture": cap, "metrics": metrics()}, suite="kld"
    )
    assert code == 1 and stage(v, "kld")["status"] == "FAIL"


def test_ab_cells_are_not_picked_up_by_a_plain_run():
    from yunshu_verify import runner
    from yunshu_verify.coverage import load_specs

    plain = runner.select(load_specs(), target="server", traits=frozenset({"chat"}))
    assert not [c for c in plain.run if c.id.startswith("ab_")]
    assert {
        c.id
        for c in runner.select(
            load_specs(), target="server", traits=frozenset({"chat"}), tier="ab"
        ).run
    } >= {"ab_identity", "ab_speed_decode_long"}


# -- generic-layer speculation cells (suite `spec`) -------------------------------------------------------------------------
def test_spec_suite_and_stage_wiring():
    assert ab.parse_suite("spec")[1] == ["gspec_identity", "gspec_speed"]
    assert ab.STAGES["gspec_identity"]["arms"] == ("base", "cand", "candoff")
    assert ab.STAGES["gspec_identity"]["capture"] and ab.STAGES["gspec_speed"]["timing"]
    from yunshu_verify.coverage import load_specs

    cells = {c.id: c for c in load_specs()}
    for st in ("gspec_identity", "gspec_speed"):
        for cid in ab.STAGES[st]["cells"]:
            assert cid in cells and tuple(cells[cid].tiers) == ("ab",), cid
    ident = cells["ab_gspec_identity"].params
    assert ident["max_tokens"] == 256 and {"copy_code", "copy_zh", "facts_2k"} == {
        p["name"] for p in ident["prompt"]
    }
    conc = cells["ab_gspec_concurrent_identity"].params
    assert conc["concurrent"] is True and len(conc["prompt"]) == 4
    sp = cells["ab_gspec_speed_decode"].params
    assert sp["mode"] == "decode" and sp["reps"] == 2


def test_spec_catalog_rows_and_exclusions_agree():
    from yunshu_verify import coverage
    from yunshu_verify.session import catalog_entry

    for mid, d in (
        ("qwen2.5-7b-instruct-4bit", "Qwen2.5-7B-Instruct-4bit"),
        ("qwen3-omni-30b-a3b-instruct-4bit", "Qwen3-Omni-30B-A3B-Instruct-4bit"),
        (
            "nemotron-3-nano-omni-30b-a3b-4bit",
            "Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit",
        ),
        ("gemma-4-e2b-it-4bit", "gemma-4-e2b-it-4bit"),
    ):
        e = catalog_entry(mid)
        assert e["dir"] == d and "chat" in e["traits"], mid
        assert e["cand_env"] == ["YUNSHU_NGRAM_DEFAULT=1"], mid
    assert catalog_entry("qwen2.5-7b-instruct-4bit")["engine"] == "LLM"
    assert "blocked_env" not in catalog_entry(
        "deepseek-v4-flash"
    )  # the head fits with streamed experts
    ids = {e.pattern for e in coverage.load_exclusions()}
    assert "setting:YUNSHU_GENERIC_HEAD=*" in ids
    assert (
        not {
            "feature:copy_rounds@generic",
            "feature:spec_under_concurrency@generic",
            "feature:draft_family_coverage@generic",
        }
        & ids
    )
    cov = {c for sp in coverage.load_specs() for c in sp.covers}
    assert {
        "feature:copy_rounds@generic",
        "feature:spec_under_concurrency@generic",
        "feature:draft_family_coverage@generic",
    } <= cov


def spec_run(
    tmp_path, repo, monkeypatch, script, model="qwen2.5-7b-instruct-4bit", **kw
):
    script = {"metrics": metrics(), "probes": speed_probes, **script}
    return run_ab(
        tmp_path, repo, monkeypatch, script, model=model, suite="spec", reps=2, **kw
    )


def test_spec_stage_arms_the_candidate_with_the_catalog_env(
    tmp_path, repo, monkeypatch
):
    code, v, gq, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"cand": "ngram", "base": "off"}},
    )
    assert code == 0, v
    assert stage(v, "gspec_identity")["status"] == "PASS"
    assert {a["name"] for a in gq.submits[0]["spec"]["arms"]} == {
        "base",
        "cand",
        "candoff",
    }
    arms = {a["name"]: a["env"] for s in gq.submits for a in s["spec"]["arms"]}
    assert arms["cand"]["YUNSHU_NGRAM_DEFAULT"] == "1"
    assert "YUNSHU_NGRAM_DEFAULT" not in arms["base"]
    assert arms["candoff"]["YUNSHU_NGRAM_DEFAULT"] == "0"
    assert "base_vs_cand" in stage(v, "gspec_identity")["numbers"]
    assert (
        stage(v, "gspec_identity")["numbers"]["base_vs_cand"]["compared"]
        == 3 + 4 + 2 + 8 + 16 + 32
    )  # every gspec cell's prompts (the row-count cells carry one prompt per row)


def test_spec_identity_fails_when_the_drafter_never_engages(
    tmp_path, repo, monkeypatch
):
    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"cand": "off", "base": "off"}},
        model="gemma-4-e2b-it-4bit",
    )
    st = stage(v, "gspec_identity")
    assert (
        code == 1
        and st["status"] == "FAIL"
        and "spec on was not tested" in st["reasons"][0]
    )


def test_a_named_spec_gap_makes_the_spec_stages_inconclusive_not_failed(
    tmp_path, repo, monkeypatch
):
    """A catalog row with a ``spec_gap`` (a known engine gap, named by its SCOPE row) makes the spec stages say so and be neither
    green nor red while no drafter engages; once one engages the stages run normally."""
    from yunshu_verify.session import catalog_entry

    def gapped(model_id):
        return {
            **catalog_entry(model_id),
            "spec_gap": "GS-EXAMPLE: no row drafter on this layer yet",
        }

    monkeypatch.setattr(abrun, "catalog_entry", gapped)
    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"cand": "off", "base": "off"}},
    )
    for name in ("gspec_identity", "gspec_speed"):
        st = stage(v, name)
        assert st["status"] == "INCONCLUSIVE" and "GS-EXAMPLE" in " ".join(
            st["reasons"]
        ), st
    assert code == 3
    (
        tmp_path / "engaged"
    ).mkdir()  # a fresh results dir: the same label would resume the first run
    code, v, _, _ = spec_run(
        tmp_path / "engaged",
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"cand": "ngram", "base": "off"}},
    )
    assert code == 0 and stage(v, "gspec_identity")["status"] == "PASS"


def test_the_dense_catalog_row_has_no_known_spec_gap():
    from yunshu_verify.session import catalog_entry

    assert not catalog_entry("qwen2.5-7b-instruct-4bit").get("spec_gap")


def test_spec_identity_names_the_cell_of_a_spec_off_mismatch(
    tmp_path, repo, monkeypatch
):
    def cap(name, cid):
        out = digest_capture()(name, cid)
        if name == "candoff" and cid == "ab_gspec_concurrent_identity":
            out["copy_code"]["logprobs"] = [-1.0, -2.0, -3.0000001]
        return out

    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": cap, "mode": {"cand": "ngram", "base": "off"}},
    )
    r = " ".join(stage(v, "gspec_identity")["reasons"])
    assert (
        code == 1 and "spec on != spec off" in r and "ab_gspec_concurrent_identity" in r
    )


def test_spec_identity_base_mismatch_fails_even_with_another_mode(
    tmp_path, repo, monkeypatch
):
    def cap(name, cid):
        return digest_capture(drift=True)(name, cid)

    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": cap, "mode": {"cand": "ngram", "base": "off"}},
    )
    assert "base != cand" in " ".join(stage(v, "gspec_identity")["reasons"])


def test_spec_stages_refuse_mixing_blocked_head_and_no_spec_off(
    tmp_path, repo, monkeypatch, capsys
):
    for extra, msg in (
        (dict(no_spec_off=True), "needs the spec-off arm"),
        (dict(suite="identity,gspec_speed"), "run alone"),
    ):
        a = args(
            tmp_path,
            repo,
            base=str(repo),
            **{"suite": "spec", "model": "qwen2.5-7b-instruct-4bit", **extra},
        )
        monkeypatch.setattr(abrun, "resolve_model_dir", lambda entry, dirs: tmp_path)
        rn = abrun.Runner(
            a, gq=FakeGq(BASE_SCRIPT), log=lambda m: None, results=Path(a.results)
        )
        assert rn.setup() == 2 and msg in capsys.readouterr().err


def test_a_separate_draft_model_lifts_the_blocked_head_setting(
    tmp_path, repo, monkeypatch, capsys
):
    a = args(
        tmp_path,
        repo,
        base=str(repo),
        suite="spec",
        model="deepseek-v4-flash",
        cand_env=["YUNSHU_GENERIC_HEAD=default", "YUNSHU_DRAFT_MODEL=/d/speculator"],
    )
    monkeypatch.setattr(abrun, "resolve_model_dir", lambda entry, dirs: tmp_path)
    rn = abrun.Runner(
        a, gq=FakeGq(BASE_SCRIPT), log=lambda m: None, results=Path(a.results)
    )
    rn.setup()
    assert "ESTREAM F3" not in capsys.readouterr().err


def test_spec_speed_stage_passes_and_catches_a_regression(tmp_path, repo, monkeypatch):
    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {
            **BASE_SCRIPT,
            "mode": {"cand": "ngram", "base": "off"},
            "metrics": metrics(cand_decode=120.0),
        },
    )
    assert stage(v, "gspec_speed")["status"] == "PASS"
    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {
            **BASE_SCRIPT,
            "mode": {"cand": "ngram", "base": "off"},
            "metrics": metrics(cand_decode=60.0),
        },
        label="slow",
    )
    assert stage(v, "gspec_speed")["status"] == "FAIL"


def test_spec_counters_pass_and_land_in_the_verdict_numbers(
    tmp_path, repo, monkeypatch
):
    code, v, _, rn = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"cand": "ngram", "base": "off"}},
    )
    assert code == 0, v
    ident = stage(v, "gspec_identity")["numbers"]["spec"]
    assert ident["cand"]["ab_gspec_identity"]["copy_code"] == {
        "drafted": 9,
        "accepted": 6,
        "accept_rate": 0.667,
    }
    assert ident["candoff"]["ab_gspec_concurrent_identity"]["copy_list"]["drafted"] == 0
    assert (
        stage(v, "gspec_speed")["numbers"]["spec"]["cand"]["ab_gspec_speed_decode"][
            "copy_prose"
        ]["accepted"]
        > 0
    )
    md = (rn.dir / "verdict.md").read_text()
    assert "cand ab_gspec_identity/copy_code drafted 9 accepted 6 (rate 0.667)" in md
    assert "cand ab_gspec_speed_decode/copy_code drafted" in md


def test_gpuq_stamps_inside_the_counters_are_not_prompts(tmp_path, repo, monkeypatch):
    """gpuq stamps device / execution_device / remote_host into every dict of a job's rows, the counters included: the
    gspec speed stage read the stamp strings as prompts and died in spec_sum (gspec-cnt-g3, 2026-11-16)."""

    def stamp(o):
        if isinstance(o, dict):
            return {
                **{k: stamp(v) for k, v in o.items()},
                "device": "m5",
                "execution_device": "m5",
                "remote_host": None,
            }
        return o

    def probes(name, cid, rnd):
        return stamp(speed_probes(name, cid, rnd))

    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"cand": "ngram", "base": "off"}, "probes": probes},
    )
    assert code == 0, v
    nums = stage(v, "gspec_speed")["numbers"]["spec"]["cand"]["ab_gspec_speed_decode"]
    assert set(nums) == {"copy_code", "copy_prose", "prose_free"}


def test_identity_cell_fails_when_the_engaged_drafter_never_drafted(
    tmp_path, repo, monkeypatch
):
    """Not only the gspec cells: an engaged drafter (mtp, dflash, ...) that drafted nothing in ab_identity means base == cand
    compared plain rows with plain rows."""

    def never(name, prompt):
        return {**spec_for(name, prompt), "drafted": 0, "accepted": 0}

    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {
            **BASE_SCRIPT,
            "capture": digest_capture(spec=never),
            "mode": {"cand": "mtp", "base": "mtp"},
        },
        suite="identity",
    )
    st = stage(v, "identity")
    assert code == 1 and st["status"] == "FAIL"
    assert "ab_identity" in " ".join(st["reasons"]) and "never drafted" in " ".join(
        st["reasons"]
    )


def test_identity_cell_fails_closed_without_counters_and_when_candoff_drafts(
    tmp_path, repo, monkeypatch
):
    def absent(name, prompt):
        return {"responses": 1, "missing": 1, "mode": None, "drafted": 0, "accepted": 0}

    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {
            **BASE_SCRIPT,
            "capture": digest_capture(spec=absent),
            "mode": {"cand": "mtp", "base": "mtp"},
        },
        suite="identity",
    )
    assert code == 1 and "no speculation counters" in " ".join(
        stage(v, "identity")["reasons"]
    )

    def off_drafts(name, prompt):
        return (
            {**spec_for("cand", prompt), "mode": "mtp"}
            if name != "base"
            else spec_for(name, prompt)
        )

    (
        tmp_path / "again"
    ).mkdir()  # a fresh results dir: the same label would resume the first run
    code, v, _, _ = run_ab(
        tmp_path / "again",
        repo,
        monkeypatch,
        {
            **BASE_SCRIPT,
            "capture": digest_capture(spec=off_drafts),
            "mode": {"cand": "mtp", "base": "mtp"},
        },
        suite="identity",
    )
    assert code == 1 and "spec-off arm drafted" in " ".join(
        stage(v, "identity")["reasons"]
    )


def test_cand_that_never_drafts_fails_the_identity_stage_naming_the_prompt(
    tmp_path, repo, monkeypatch
):
    def never(name, prompt):
        return (
            {**spec_for(name, prompt), "drafted": 0, "accepted": 0}
            if name == "cand"
            else spec_for(name, prompt)
        )

    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {
            "capture": digest_capture(spec=never),
            "mode": {"cand": "ngram", "base": "off"},
        },
    )
    st = stage(v, "gspec_identity")
    assert code == 1 and st["status"] == "FAIL"
    r = " ".join(st["reasons"])
    assert (
        "copy_code: drafter engaged by label but never drafted/accepted (drafted 0, accepted 0)"
        in r
    )
    assert "copy_zh: drafter engaged by label but never drafted/accepted" in r
    assert "facts_2k" not in r  # only the copy prompts must draft


def test_cand_that_drafts_but_never_accepts_fails(tmp_path, repo, monkeypatch):
    def drafts_only(name, prompt):
        return (
            {**spec_for(name, prompt), "accepted": 0}
            if name == "cand"
            else spec_for(name, prompt)
        )

    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {
            "capture": digest_capture(spec=drafts_only),
            "mode": {"cand": "ngram", "base": "off"},
        },
    )
    assert (
        code == 1
        and "drafter engaged by label but never drafted/accepted"
        in " ".join(stage(v, "gspec_identity")["reasons"])
    )


def test_candoff_that_drafts_fails_the_identity_stage(tmp_path, repo, monkeypatch):
    def leaks(name, prompt):
        return (
            {**spec_for(name, prompt), "drafted": 4}
            if name == "candoff"
            else spec_for(name, prompt)
        )

    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {
            "capture": digest_capture(spec=leaks),
            "mode": {"cand": "ngram", "base": "off"},
        },
    )
    r = " ".join(stage(v, "gspec_identity")["reasons"])
    assert code == 1 and "spec-off arm drafted 4 tokens (must be 0)" in r


@pytest.mark.parametrize("missing", ["absent", "partial"])
def test_missing_counters_fail_closed_in_the_identity_stage(
    tmp_path, repo, monkeypatch, missing
):
    def gone(name, prompt):
        if name != "cand":
            return spec_for(name, prompt)
        return None if missing == "absent" else {**spec_for(name, prompt), "missing": 1}

    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {
            "capture": digest_capture(spec=gone),
            "mode": {"cand": "ngram", "base": "off"},
        },
    )
    st = stage(v, "gspec_identity")
    assert code == 1 and st["status"] == "FAIL"
    assert "no speculation counters in the response" in " ".join(st["reasons"])


def test_speed_stage_fails_when_the_spec_on_arm_never_drafts(
    tmp_path, repo, monkeypatch
):
    def probes(name, cid, rnd):
        if cid == "ab_gspec_speed_decode" and name == "cand":
            return {
                "spec": {
                    p: {**spec_for(name, p), "drafted": 0, "accepted": 0}
                    for p in ("copy_code", "copy_prose", "prose_free")
                }
            }
        return speed_probes(name, cid, rnd)

    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"cand": "ngram", "base": "off"}, "probes": probes},
    )
    st = stage(v, "gspec_speed")
    assert code == 1 and st["status"] == "FAIL"
    assert "copy_code: drafter engaged by label but never drafted/accepted" in " ".join(
        st["reasons"]
    )


def test_speed_stage_fails_closed_without_any_counters(tmp_path, repo, monkeypatch):
    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {
            **BASE_SCRIPT,
            "mode": {"cand": "ngram", "base": "off"},
            "probes": lambda *a: {},
        },
    )
    st = stage(v, "gspec_speed")
    assert code == 1 and st["status"] == "FAIL"
    assert "no speculation counters in the response" in " ".join(st["reasons"])


def test_golden_concurrent_digest_must_equal_solo(monkeypatch):
    from yunshu_verify.executors import Fail, golden

    prompts = [{"name": f"p{i}", "text": f"q{i}"} for i in range(3)]
    cell = SimpleNamespace(
        params={
            "mode": "digest",
            "concurrent": True,
            "prompt": prompts,
            "max_tokens": 4,
        }
    )
    calls: list[str] = []

    def fake(ctx, it, p, extra):
        calls.append(it["name"])
        bad = ctx == "bad" and len(calls) > 3 and it["name"] == "p1"
        return {
            "digest": "X" if bad else it["name"],
            "n": 1,
            "prompt_tokens": 1,
            "tokens": ["t"],
            "logprobs": [0.0],
            "spec": {},
        }

    monkeypatch.setattr(golden, "_digest_one", fake)
    monkeypatch.setattr(golden.w, "thinking_off", lambda c: {})
    monkeypatch.setattr(golden.w, "card", lambda ctx: None)
    out = golden._capture(cell, "ok")
    assert sorted(out) == ["p0", "p1", "p2"] and len(calls) == 6
    calls.clear()
    with pytest.raises(Fail, match="p1: concurrent answer differs"):
        golden._capture(cell, "bad")
    with pytest.raises(ValueError, match="concurrent"):
        golden.validate(
            SimpleNamespace(
                params={
                    "mode": "logprobs",
                    "concurrent": True,
                    "window": prompts,
                    "k": 1,
                    "max_kld": 1,
                    "min_top1": 1,
                }
            )
        )


def digest(name_tokens, n_prompt=10):
    return {
        "digest": "".join(name_tokens),
        "n": len(name_tokens),
        "prompt_tokens": n_prompt,
        "tokens": list(name_tokens),
        "logprobs": [-1.0] * len(name_tokens),
    }


def test_followup_drift_is_excused_only_for_a_turn2_item_with_equal_token_counts():
    base = {"a": digest("abc"), "a@turn2": digest("xyz")}
    cand = {"a": digest("abc"), "a@turn2": digest("xyw")}
    assert not ab.compare_digests(base, cand, strict=False)["ok"]
    r = ab.compare_digests(base, cand, strict=False, followup_drift_ok=True)
    assert r["ok"] and r["followup_drift"] == ["a@turn2"]
    longer = {"a": digest("abc"), "a@turn2": digest("xyzw")}
    assert not ab.compare_digests(base, longer, strict=False, followup_drift_ok=True)[
        "ok"
    ]  # a different length is never drift
    first = {"a": digest("abd"), "a@turn2": digest("xyz")}
    assert not ab.compare_digests(base, first, strict=False, followup_drift_ok=True)[
        "ok"
    ]  # turn 1 is always strict
    assert not ab.compare_digests(base, cand, strict=True, followup_drift_ok=True)[
        "ok"
    ]  # spec on vs off is always strict


def test_input_and_arith_allowances_list_instead_of_failing():
    base = {"p": digest("abc", 10), "q": digest("abc", 10)}
    retok = {"p": digest("abc", 11), "q": digest("abc", 10)}
    assert not ab.compare_digests(base, retok, strict=False)["ok"]
    r = ab.compare_digests(base, retok, strict=False, input_change_ok=True)
    assert r["ok"] and r["input_changed"] and r["compared"] == 1
    diff = {"p": digest("abd", 10), "q": digest("abc", 10)}
    r = ab.compare_digests(base, diff, strict=False, arith_change_ok=True)
    assert r["ok"] and r["arith_changed"]
    assert not ab.compare_digests(base, diff, strict=True, arith_change_ok=True)[
        "ok"
    ]  # spec on == off stays strict


def test_arith_change_ok_requires_the_reference_check(tmp_path, repo, monkeypatch):
    from yunshu_verify import abkld

    monkeypatch.setattr(
        abkld, "applicable", lambda model, decode: "no capture hooks for this family"
    )
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture(drift=True), "metrics": metrics()},
        suite="identity",
        arith_change_ok=True,
    )
    assert [s["name"] for s in v["stages"]] == ["identity", "kld_ref", "kld_ref_decode"]
    assert (
        stage(v, "identity")["status"] == "PASS"
        and stage(v, "identity")["numbers"]["arith_changed"]
    )
    assert (
        stage(v, "kld_ref")["status"] == "FAIL" and code == 1
    )  # an excused digest change with no reference check is a failure


def test_kld_ref_not_applicable_is_inconclusive_when_asked_for(
    tmp_path, repo, monkeypatch
):
    from yunshu_verify import abkld

    monkeypatch.setattr(abkld, "applicable", lambda model, decode: "no capture hooks")
    code, v, gq, _ = run_ab(
        tmp_path, repo, monkeypatch, {"capture": digest_capture()}, suite="kld-ref"
    )
    assert (
        code == 3 and stage(v, "kld_ref")["status"] == "INCONCLUSIVE" and not gq.submits
    )


def test_spec_mode_change_ok_compares_candidate_on_with_off_only(
    tmp_path, repo, monkeypatch
):
    modes = {"base": "off", "cand": "mtp", "candoff": "off"}
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture(), "mode": modes},
        suite="identity",
        spec_mode_change_ok=True,
    )
    assert (
        stage(v, "identity")["status"] == "PASS"
        and "spec_mode_change" in stage(v, "identity")["numbers"]
    )
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture(), "mode": {"base": "mtp", "cand": "mtp"}},
        suite="identity",
        spec_mode_change_ok=True,
        label="t2",
    )
    assert stage(v, "identity")["status"] == "FAIL"  # equal modes are not a mode change
    # a deliberate drop to spec off (MTP calibration): nothing to turn off is N/A with its reason, not a FAIL (run a12b-qwen3.5-0.8b: 10 items, 0 mismatches, read FAIL)
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture(), "mode": {"base": "mtp", "cand": "off"}},
        suite="identity",
        spec_mode_change_ok=True,
        label="t3",
    )
    st = stage(v, "identity")
    assert (
        st["status"] == "PASS"
        and "not applicable" in st["numbers"]["spec_on_vs_off"]
        and st["numbers"]["base_vs_cand"]["mismatches"] == []
    ), st


def test_an_arm_with_its_own_venv_serves_from_it_and_keys_on_the_wheels(tmp_path):
    tree = tmp_path / "tree"
    (tree / ".venv/bin").mkdir(parents=True)
    (tree / ".venv/bin/python").write_text("")
    site = tree / ".venv/lib/python3.13/site-packages/mlx-0.1.dist-info"
    site.mkdir(parents=True)
    (site / "RECORD").write_text("a,sha256=1,2")
    arm = abrun.Arm("cand", "x", "c" * 40, tree, "")
    assert (
        arm.python is None and "-v" not in arm.key
    )  # unmarked: the harness's interpreter
    (tree / ".verify-own-venv").write_text("")
    assert arm.python == str(tree / ".venv/bin/python") and "-v" in arm.key
    before = arm.key
    (site / "RECORD").write_text("a,sha256=9,2")
    assert arm.key != before  # a rebuilt wheel never reuses another build's verdict


def test_the_queue_client_does_not_import_the_old_harness():
    from yunshu_verify import gpuq, queue

    assert queue.gpuq_client().__class__ is gpuq.Gpuq
    assert (
        "scripts.verify" not in Path(queue.__file__).read_text()
        and "scripts.verify" not in Path(gpuq.__file__).read_text()
    )


def probe_evidence(cand_tpr=7.0, none=False):
    def ev(name, cid):
        if cid != "ab_probe":
            return {}
        if none:
            return {"no_counters": "no round counter line in the server log"}
        c = json.loads(json.dumps(PROBE_OK))
        if name == "cand":
            c["cells"][0]["tpr"] = cand_tpr
        return c

    return ev


def test_probe_counters_moved_fail_and_unchanged_pass(tmp_path, repo, monkeypatch):
    script = {"capture": digest_capture(), "evidence": probe_evidence(7.0)}
    code, v, _, _ = run_ab(tmp_path, repo, monkeypatch, script, suite="probe")
    assert code == 0 and stage(v, "probe")["status"] == "PASS"
    script = {"capture": digest_capture(), "evidence": probe_evidence(5.0)}
    code, v, _, _ = run_ab(
        tmp_path, repo, monkeypatch, script, suite="probe", label="t2"
    )
    assert code == 1 and "tokens/round" in stage(v, "probe")["reasons"][0]


def test_probe_without_counters_hands_over_to_speed_else_fails(
    tmp_path, repo, monkeypatch
):
    script = {"capture": digest_capture(), "evidence": probe_evidence(none=True)}
    code, v, _, _ = run_ab(tmp_path, repo, monkeypatch, script, suite="probe")
    assert (
        code == 1 and "no counter evidence" in stage(v, "probe")["reasons"][0]
    )  # no evidence is not a pass
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**script, "metrics": metrics()},
        suite="probe,speed_long",
        label="t2",
    )
    assert (
        stage(v, "probe")["status"] == "PASS"
        and "speed stage decides" in stage(v, "probe")["numbers"]["inconclusive"]
    )


def test_smoke_engaged_checks_judge_the_candidate(tmp_path, repo, monkeypatch):
    class Gq(FakeGq):
        def submit(self, label, argv, **kw):
            jid = super().submit(label, argv, **kw)
            path = Path(kw["out"])
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for r in rows:
                if r["t"] == "arm" and r["arm"] == "cand":
                    r["log_matches"] = {
                        rx: rx == "mtp ready"
                        for rx in r.get("want", ["mtp ready", "never printed"])
                    }
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return jid

    monkeypatch.setattr(abrun, "resolve_model_dir", lambda entry, dirs: tmp_path)
    a = args(
        tmp_path,
        repo,
        base=str(repo),
        suite="smoke",
        engaged=["log:mtp ready", "log:never printed", "spec:dflash"],
    )
    rn = abrun.Runner(
        a,
        gq=Gq({"capture": digest_capture()}),
        log=lambda m: None,
        results=Path(a.results),
    )
    assert rn.run() == 1
    reasons = " ".join(
        json.loads((rn.dir / "verdict.json").read_text())["stages"][0]["reasons"]
    )
    assert (
        "never printed" in reasons
        and "dflash" in reasons
        and "mtp ready" not in reasons
    )
    with pytest.raises(ValueError, match="tfbench"):
        from yunshu_verify.abstages import engaged_specs

        engaged_specs(["field:KEY=x"])


def mem_metrics(cand_extra=0.0):
    def m(name, cid, rnd, n):
        if cid != "ab_memory":
            return []
        base = {"mem_peak_gib": 20.0, "mem_footprint_gib": 18.0}
        return [
            {
                "name": k,
                "value": v + (cand_extra if name == "cand" else 0.0),
                "unit": "GiB",
                "kind": "memory",
                "ctx": 8192,
            }
            for k, v in base.items()
        ]

    return m


def test_memory_regression_beyond_tolerance_fails(tmp_path, repo, monkeypatch):
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture(), "metrics": mem_metrics(0.1)},
        suite="memory,smoke",
    )
    assert stage(v, "memory")["status"] == "PASS"  # +0.1 GiB is inside 3 % + 0.25 GiB
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture(), "metrics": mem_metrics(2.0)},
        suite="memory",
        label="t2",
    )
    assert code == 1 and "mem_peak_gib@8192" in " ".join(stage(v, "memory")["reasons"])


def mem_metrics_by_name(cand_extra: dict[str, float]):
    """The memory cell's gated metrics (Metal peak and active during the request, the idle state and the footprint after the idle release) plus its evidence-only ones
    (the footprint right after the request and the allocator cache); ``cand_extra`` moves single metrics of the candidate."""
    base = {
        "mem_peak_gib": 20.0,
        "mem_active_gib": 18.0,
        "mem_footprint_gib": 19.0,
        "mem_cache_gib": 0.6,
        "mem_idle_active_gib": 17.5,
        "mem_idle_other_gib": 0.0,
        "mem_idle_footprint_gib": 18.2,
    }

    def m(name, cid, rnd, n):
        if cid != "ab_memory":
            return []
        return [
            {
                "name": k,
                "value": v + (cand_extra.get(k, 0.0) if name == "cand" else 0.0),
                "unit": "GiB",
                "kind": "memory",
                "ctx": 8192,
            }
            for k, v in base.items()
        ]

    return m


def test_an_allocator_cache_bump_in_the_footprint_does_not_fail_the_memory_cell(
    tmp_path, repo, monkeypatch
):
    """B11 (W-BLOCKCOV's 32K owner probe): the footprint right after a request carried +0.5 GiB that was +0.51 GiB of allocator cache, and the loaded-state footprint varies ~1 GiB run to run,
    while Metal active bytes and the Metal peak were equal in both arms. The cell gates the peak, the active bytes and the idle-release state; the footprint and the cache are reported, never gated."""
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {
            "capture": digest_capture(),
            "metrics": mem_metrics_by_name(
                {"mem_footprint_gib": 2.0, "mem_cache_gib": 2.0}
            ),
        },
        suite="memory",
    )
    st = stage(v, "memory")
    assert st["status"] == "PASS", st["reasons"]
    assert st["numbers"]["not_gated"]["cand"][
        "mem_cache_gib@8192"
    ] == 2.6 and "mem_footprint_gib@8192" not in " ".join(
        c["metric"] for c in st["numbers"]["cells"]
    )


def test_the_active_bytes_and_the_idle_release_footprint_still_gate_the_memory_cell(
    tmp_path, repo, monkeypatch
):
    for label, extra, metric in (
        ("a", {"mem_active_gib": 2.0}, "mem_active_gib@8192"),
        ("b", {"mem_idle_footprint_gib": 1.0}, "mem_idle_footprint_gib"),
    ):
        code, v, _, _ = run_ab(
            tmp_path,
            repo,
            monkeypatch,
            {"capture": digest_capture(), "metrics": mem_metrics_by_name(extra)},
            suite="memory",
            label=f"t-{label}",
        )
        assert code == 1 and metric in " ".join(stage(v, "memory")["reasons"])


def test_needle_net_loss_beyond_the_allowance_fails():
    base = {"ctx1": {"a": True, "b": True, "c": True}}
    assert ab.needle_compare(base, {"ctx1": {"a": True, "b": True, "c": False}})[
        "ok"
    ]  # one item is the allowance
    r = ab.needle_compare(base, {"ctx1": {"a": True, "b": False, "c": False}})
    assert not r["ok"] and r["net"] == -2
    assert not ab.needle_compare(base, {"ctx1": {"a": True}})[
        "ok"
    ]  # a missing item is a failure, not a skip


def test_quality_pairs_the_arms_and_fails_on_a_net_loss(tmp_path, repo, monkeypatch):
    from yunshu_verify import abstages

    monkeypatch.setattr(abstages, "missing_deps", lambda py, tree: [])
    code, v, gq, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture()},
        suite="quality",
        mmlu_n=20,
    )
    assert (
        code == 0 and stage(v, "quality")["status"] == "PASS" and len(gq.submits) == 2
    )  # one job per arm
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture(), "quality_wrong": {"cand": 3}},
        suite="quality",
        mmlu_n=20,
        label="t2",
    )
    assert code == 1 and "net -3" in stage(v, "quality")["reasons"][0]


def test_quality_refuses_an_interpreter_that_lacks_a_dependency(
    tmp_path, repo, monkeypatch
):
    from yunshu_verify import abstages

    monkeypatch.setattr(abstages, "missing_deps", lambda py, tree: ["xxhash"])
    code, v, gq, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture()},
        suite="quality",
        mmlu_n=20,
    )
    assert (
        code == 2 and "lacks xxhash" in v["infra_error"] and not gq.submits
    )  # refused before any GPU work


def test_conc_is_one_paired_job_of_warm_streams_with_a_five_percent_tolerance(
    tmp_path, repo, monkeypatch
):
    # 11-23: the rounds protocol (one cold 32K sample per arm per round, a fresh prompt each) swung +-9..14 % between identical arms
    script = {
        "capture": digest_capture(),
        "pairs": {"verdict": "PASS", "why": [], "rows": [ROW]},
    }
    code, v, gq, _ = run_ab(tmp_path, repo, monkeypatch, script, suite="conc")
    assert code == 0 and stage(v, "conc")["status"] == "PASS", v
    assert len(gq.submits) == 1 and gq.submits[0]["kw"]["quiet"] is True
    spec = gq.submits[0]["spec"]
    assert [w["kind"] for w in spec["workloads"]] == ["conc_decode", "conc_decode"]
    assert [w["tag"] for w in spec["workloads"]] == ["1", "2"]
    assert spec["tol_pct"] == 5.0 and spec["resident"] is True
    assert stage(v, "conc")["numbers"]["pairs"] == [ROW]


def test_engaged_stage_judges_the_stage_own_candidate_log_and_fails_closed(
    tmp_path, repo, monkeypatch
):
    """`--engaged log:REGEX --engaged-stage conc`: the regex is searched in the candidate servers' logs of the conc stage (a multi-row feature prints only when rows run together),
    not in the single-row round-0 smoke log; a stage that left no candidate log, or a log without the line, fails."""
    base = {
        "capture": digest_capture(),
        "pairs": {"verdict": "PASS", "why": [], "rows": [ROW]},
    }
    kw = {
        "suite": "conc",
        "engaged": ["log:stacked layers: 2 rows"],
        "engaged_stage": "conc",
    }
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**base, "stage_log": "INFO driver: stacked layers: 2 rows\n"},
        **kw,
    )
    st = stage(v, "conc")
    assert (
        code == 0
        and st["status"] == "PASS"
        and st["numbers"]["engaged_ok"] is True
        and st["numbers"]["engaged_stage"] == "conc"
    )
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**base, "stage_log": "INFO driver: one row\n"},
        label="t2",
        **kw,
    )
    st = stage(v, "conc")
    assert (
        code == 1
        and st["status"] == "FAIL"
        and "feature not engaged" in st["reasons"][0]
        and "conc server logs" in st["reasons"][0]
    )
    # the stage left no candidate log: nothing proves the path
    code, v, _, _ = run_ab(tmp_path, repo, monkeypatch, base, label="t3", **kw)
    st = stage(v, "conc")
    assert (
        st["status"] == "FAIL"
        and "recorded no candidate server log" in st["reasons"][0]
    )


def test_a_speed_stage_whose_cells_never_ran_is_infra_with_the_reason_not_no_comparable_metrics(
    tmp_path, repo, monkeypatch
):
    """fv2-omni-ctx-1201: the model did not load on that tree, every speed_long cell was NOT_RUN, and the verdict read FAIL "no comparable speed metrics"."""
    cells = ab.STAGES["speed_long"]["cells"]
    status = {
        (arm, c): ("NOT_RUN", [f"arm session did not run: model load failed ({arm})"])
        for arm in ("base", "cand")
        for c in cells
    }
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture(), "status": status},
        suite="speed_long",
    )
    st = stage(v, "speed_long")
    assert (
        st["status"] == "INFRA"
        and "model load failed" in " ".join(st["reasons"])
        and "no comparable" not in " ".join(st["reasons"])
    ), st


def test_conc_regression_fails_and_speed_tol_overrides(tmp_path, repo, monkeypatch):
    script = {
        "capture": digest_capture(),
        "pairs": {
            "verdict": "FAIL",
            "why": ["conc_decode:2: +9.0% worse"],
            "rows": [ROW],
        },
    }
    code, v, gq, _ = run_ab(tmp_path, repo, monkeypatch, script, suite="conc")
    assert stage(v, "conc")["status"] == "FAIL"
    code, v, gq, _ = run_ab(
        tmp_path, repo, monkeypatch, script, suite="conc", label="t2", speed_tol=3.0
    )
    assert gq.submits[0]["spec"]["tol_pct"] == 3.0


def test_the_gate_and_the_probes_build_their_jobs(tmp_path):
    from yunshu_verify import gate, probes

    assert [s for s in gate.DEFAULT_STAGES] == [
        "install",
        "serve-27b",
        "families",
        "agent-sessions",
        "long",
        "soak-mmlu",
        "soak-realistic",
    ]
    ok, why = gate.judge_rows(
        [
            {"check": "install.a", "status": "PASS"},
            {"check": "install.b", "status": "SKIP"},
        ],
        "install.",
    )
    assert not ok and "install.b" in why[0]  # a SKIP fails unless the row is optional
    ok, _ = gate.judge_long(
        {
            "overall": "PASS",
            "exit_code": 0,
            "stages": [{"name": "identity", "status": "PASS"}],
        },
        ["identity", "apc"],
    )
    assert not ok  # a planned stage missing from the verdict is a failure
    jobs = probes.build("console", tmp_path, "/m", tmp_path / "w")
    assert (
        jobs[0].argv[-2:] == ["--out", "{out}"]
        and jobs[0].validate is probes.console_valid
    )


def test_probe_validators_fail_closed(tmp_path):
    from yunshu_verify import probes

    f = tmp_path / "o.jsonl"
    f.write_text("")
    for fn in (
        probes.console_valid,
        probes.toolparse_valid,
        probes.lane_bandwidth_valid,
        probes.qwen4_mtp_valid,
        probes.telemetry_valid,
    ):
        assert not fn(f)[0]  # no evidence is not a pass
    f.write_text(
        json.dumps(
            {
                "complete": True,
                "rows": [
                    {"kind": k, "ok": True}
                    for k in ("forced", "stream", "structural", "structural_tool")
                ],
            }
        )
    )
    assert probes.toolparse_valid(f)[0]
    f.write_text(
        json.dumps({"complete": True, "rows": [{"kind": "forced", "ok": True}]})
    )
    assert not probes.toolparse_valid(f)[0]
    f.write_text(
        json.dumps(
            {
                "complete": True,
                "summary": {"gpu_peak_watts": 30, "gpu_mhz_max": 1400, "die_max_c": 60},
            }
        )
    )
    assert probes.telemetry_valid(f)[0]
    f.write_text(
        json.dumps(
            {
                "complete": True,
                "summary": {"gpu_peak_watts": 0, "gpu_mhz_max": 1400, "die_max_c": 60},
            }
        )
    )
    assert not probes.telemetry_valid(f)[0]


def test_preflight_maps_changed_modules_to_their_tests(tmp_path):
    from yunshu_verify import preflight

    (tmp_path / "python/pkg").mkdir(parents=True)
    (tmp_path / "python/pkg/mapped.py").write_text("X = 1\n")
    (tmp_path / "python/pkg/orphan.py").write_text("Y = 2\n")
    (tmp_path / "tests/unit").mkdir(parents=True)
    (tmp_path / "tests/unit/test_mapped.py").write_text("from pkg.mapped import X\n")
    assert preflight.unmapped_python_files(
        ["python/pkg/mapped.py", "python/pkg/orphan.py"], tmp_path
    ) == ["python/pkg/orphan.py"]
    assert (
        preflight.unmapped_python_files(
            ["python/pkg/orphan.py"],
            tmp_path,
            {"python/pkg/orphan.py": "covered elsewhere"},
        )
        == []
    )
    allow = tmp_path / "allow.txt"
    allow.write_text("python/pkg/x.py\n")
    import pytest as _pt

    monkey = _pt.MonkeyPatch()
    monkey.setattr(preflight, "ALLOWLIST", allow)
    with _pt.raises(ValueError, match="needs a path and a"):
        preflight.load_allowlist()
    monkey.undo()


def test_probe_ignores_the_device_stamps_gpuq_puts_on_every_dict(
    tmp_path, repo, monkeypatch
):
    stamp = {"device": "m5", "execution_device": "m5", "remote_host": None}

    def polluted(name, cid):
        if cid != "ab_probe":
            return {}
        ev = json.loads(json.dumps(PROBE_OK))
        ev["cells"][0]["stages"] = {
            "turn": {
                "ids": 5,
                "hit": 0,
                "total": 40.0,
                "stages": {"wait_first": 39.0, **stamp},
                **stamp,
            },
            "fn": None,
            **stamp,
        }
        return {**ev, **stamp}

    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture(), "evidence": polluted},
        suite="probe",
    )
    assert code == 0 and stage(v, "probe")["status"] == "PASS", stage(v, "probe")


def test_long_context_sessions_reserve_the_measured_memory(tmp_path, repo, monkeypatch):
    """A 0.8B model peaked at 30.7 GB on a 128K ladder against a 10 GB reservation: a long suite reserves the catalog's measured
    long-context memory (else weights + headroom), a short one the plain reservation."""
    from yunshu_verify import queue as q
    from yunshu_verify.session import catalog_entry

    entry = catalog_entry("qwen3.5-0.8b-mlx-bf16")
    assert (
        q.mem_gb(entry, None, long=True) >= 31
        and q.mem_gb({**entry, "mem_gb": 12}, None) == 12
    )
    assert (
        q.mem_gb({"id": "x", "mem_gb": 12}, None, long=True) == 12 + q.LONG_HEADROOM_GB
    )  # no measurement: headroom on top
    code, v, gq, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics()},
        suite="identity,longqa",
    )
    assert gq.submits and all(s["kw"]["mem_gb"] >= 31 for s in gq.submits)
    code, v, gq, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics()},
        suite="identity",
        label="t2",
    )
    assert all(s["kw"]["mem_gb"] < 31 for s in gq.submits)


def test_probe_timing_noise_is_left_to_the_speed_stage_but_counters_are_not(
    tmp_path, repo, monkeypatch
):
    def staged(cand_wait=60.0, cand_tpr=7.0):
        def ev(name, cid):
            if cid != "ab_probe":
                return {}
            c = json.loads(json.dumps(PROBE_OK))
            wait = cand_wait if name == "cand" else 26.0
            c["cells"][0]["stages"] = {
                "turn": {
                    "ids": 5,
                    "hit": 0,
                    "total": wait + 0.5,
                    "stages": {"wait_first": wait},
                },
                "fn": None,
            }
            c["stage_lines"] = True
            if name == "cand":
                c["cells"][0]["tpr"] = cand_tpr
            return c

        return ev

    noisy = {"capture": digest_capture(), "evidence": staged(), "metrics": metrics()}
    code, v, _, _ = run_ab(tmp_path, repo, monkeypatch, noisy, suite="probe,speed_long")
    assert (
        stage(v, "probe")["status"] == "PASS"
        and stage(v, "probe")["numbers"]["timing_flags_left_to_speed"]
    )
    code, v, _, _ = run_ab(
        tmp_path, repo, monkeypatch, noisy, suite="probe", label="t2"
    )
    assert (
        stage(v, "probe")["status"] == "FAIL"
    )  # no speed stage to decide: the timing flag stands
    moved = {
        "capture": digest_capture(),
        "evidence": staged(cand_wait=26.0, cand_tpr=5.0),
        "metrics": metrics(),
    }
    code, v, _, _ = run_ab(
        tmp_path, repo, monkeypatch, moved, suite="probe,speed_long", label="t3"
    )
    assert (
        stage(v, "probe")["status"] == "FAIL"
        and "tokens/round" in stage(v, "probe")["reasons"][0]
    )  # counters are the probe's verdict


# -- the paired speed stage (one job, resident servers, interval verdict) --------------------------------------------------
ROW = {
    "metric": "decode",
    "n_pairs": 24,
    "verdict": "ok",
    "delta_pct": 0.2,
    "ci_pct": [-0.5, 0.9],
    "mde_pct": 0.7,
    "tol_pct": 2.0,
    "worse_pct": -0.2,
    "worse_ci_pct": [-0.9, 0.5],
}


def test_paired_speed_is_one_quiet_job_with_both_servers_resident(
    tmp_path, repo, monkeypatch
):
    script = {
        "capture": digest_capture(),
        "pairs": {"verdict": "PASS", "why": [], "rows": [ROW]},
    }
    code, v, gq, _ = run_ab(tmp_path, repo, monkeypatch, script, suite="speed")
    assert code == 0 and v["overall"] == "PASS", v
    assert len(gq.submits) == 1 and gq.submits[0]["kw"]["quiet"] is True
    spec = gq.submits[0]["spec"]
    assert [a["name"] for a in spec["arms"]] == ["base", "cand"] and spec[
        "resident"
    ] is True
    assert {w["kind"] for w in spec["workloads"]} == {
        "decode",
        "ttft_warm",
        "ttft_prefix",
        "ttft_cold",
        "decode_ctx",  # the default plan carries the 32K cells (long-requests-first)
    }
    assert any(w["size"] >= 32768 for w in spec["workloads"])
    assert stage(v, "speed")["numbers"]["pairs"] == [ROW]


def test_paired_speed_regression_fails_with_its_interval(tmp_path, repo, monkeypatch):
    why = ["decode: +6.0% worse (CI of worseness [5.1, 6.9], 24 pairs, tolerance 2.0%)"]
    script = {
        "capture": digest_capture(),
        "pairs": {
            "verdict": "FAIL",
            "why": why,
            "rows": [{**ROW, "verdict": "regression"}],
        },
    }
    code, v, _, _ = run_ab(tmp_path, repo, monkeypatch, script, suite="speed")
    assert v["overall"] == "FAIL" and "6.0% worse" in " ".join(
        stage(v, "speed")["reasons"]
    )


def test_paired_speed_undecided_is_inconclusive_with_the_detectable_effect(
    tmp_path, repo, monkeypatch
):
    why = [
        "decode: not decided after 60 pairs (delta 1.0% CI [-3.0, 5.0], minimum detectable effect +-4.0%; stopped: pair cap 60)"
    ]
    script = {
        "capture": digest_capture(),
        "pairs": {
            "verdict": "INCONCLUSIVE",
            "why": why,
            "rows": [{**ROW, "verdict": "inconclusive"}],
        },
    }
    code, v, _, _ = run_ab(tmp_path, repo, monkeypatch, script, suite="speed")
    assert v["overall"] == "INCONCLUSIVE" and "minimum detectable effect" in " ".join(
        stage(v, "speed")["reasons"]
    )


def test_paired_speed_in_a_contended_job_is_not_a_pass(tmp_path, repo, monkeypatch):
    script = {
        "capture": digest_capture(),
        "pairs": {"verdict": "PASS", "why": [], "rows": [ROW]},
    }
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        script,
        gq_kw={"contended": [0, 1, 2]},
        suite="speed",
    )
    assert v["overall"] == "INCONCLUSIVE" and "timing not trusted" in " ".join(
        stage(v, "speed")["reasons"]
    )
    st = stage(v, "speed")
    # void as ENV, not noise
    assert st["reasons"][0].startswith("ENV: ") and st["numbers"]["env_void"] is True


def test_a_regression_measured_in_a_contended_job_is_void_not_a_fail(
    tmp_path, repo, monkeypatch
):
    """A slowdown seen while the host was busy is not evidence about the change: ENV, rerun when quiet (the FN negative control read +39% base drift under load)."""
    why = ["decode: +6.0% worse (CI of worseness [5.1, 6.9], 24 pairs, tolerance 2.0%)"]
    script = {
        "capture": digest_capture(),
        "pairs": {
            "verdict": "FAIL",
            "why": why,
            "rows": [{**ROW, "verdict": "regression"}],
        },
    }
    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        script,
        gq_kw={"contended": [0, 1, 2]},
        suite="speed",
    )
    st = stage(v, "speed")
    assert (
        v["overall"] == "INCONCLUSIVE"
        and st["numbers"]["measured_verdict"] == "FAIL"
        and st["reasons"][0].startswith("ENV: ")
    )


def test_paired_speed_job_without_a_complete_record_is_infra(
    tmp_path, repo, monkeypatch
):
    script = {
        "capture": digest_capture(),
        "pairs": {"verdict": "PASS", "why": [], "rows": [ROW]},
    }
    code, v, _, _ = run_ab(
        tmp_path, repo, monkeypatch, script, gq_kw={"incomplete": [0]}, suite="speed"
    )
    assert code == 2 and v["overall"] == "INFRA_ERROR"


def test_a_job_the_operator_cancelled_is_never_resubmitted(tmp_path, repo, monkeypatch):
    """gpuq cancel is an answer: one submit, a CANCELLED verdict that names the cancel, not INFRA (27 of 61 'INFRA' runs in 7 days
    were operator cancels); the old loop reran it as an incomplete job."""
    r = repo
    a = args(tmp_path, repo, base=str(r), suite="identity")
    monkeypatch.setattr(abrun, "resolve_model_dir", lambda entry, dirs: tmp_path)
    gq = FakeGq({"capture": digest_capture()})
    gq.cancel = {"job0"}
    rn = abrun.Runner(a, gq=gq, log=lambda m: None, results=Path(a.results))
    code = rn.run()
    v = json.loads((rn.dir / "verdict.json").read_text())
    assert len(gq.submits) == 1, "no second attempt after a cancel"
    assert v["overall"] == "CANCELLED" and code == 5 and not v["infra_error"]
    assert "cancelled by the operator" in v["cancelled"]
    assert "操作員取消" in (rn.dir / "verdict.md").read_text()


def test_an_infra_stage_without_a_raised_error_still_carries_its_cause(
    tmp_path, repo, monkeypatch
):
    from yunshu_verify import ab

    stages = [
        {
            "name": "identity",
            "status": "INFRA",
            "reasons": ["arm base: server never ready", "x"],
        }
    ]
    assert ab.overall(stages, ["identity"]) == ("INFRA_ERROR", 2)
    assert (
        ab.infra_cause(stages, ["identity"])
        == "identity: arm base: server never ready; x"
    )
    assert (
        ab.infra_cause(
            [{"name": "identity", "status": "INFRA", "reasons": []}], ["identity"]
        )
        == "identity: no reason recorded"
    )


class _SmokeStub(ExtraStages):
    """Just what stage_smoke touches: no server, the round-0 arm events given."""

    def __init__(self, arm_events):
        self.rounds_state = {0: {"capture": arm_events}}
        self.a = SimpleNamespace(engaged=[])

    def hard(self, cells, arms, timing=False):
        return [], []

    def arm_mode(self, arm):
        return None, "mtp"

    def stage_result(self, name, fail, infra, nums):
        return {"fail": fail, "infra": infra, "nums": nums}


def _arm_event(arm, kinds):
    return {"t": "arm", "arm": arm, "kernel_fallbacks": kinds}


def test_smoke_fails_when_only_the_candidate_fell_back_to_the_upstream_path():
    bad = _SmokeStub(
        [_arm_event("base", []), _arm_event("cand", ["attn_prefill_header"])]
    ).stage_smoke()
    assert "attn_prefill_header" in bad["fail"][0]
    same = _SmokeStub(
        [_arm_event("base", ["x"]), _arm_event("cand", ["x"])]
    ).stage_smoke()
    assert same["fail"] == []


def test_layer_native_kinds_are_compared_when_both_arms_declare_layers_and_skipped_otherwise():
    """MODM P0: layer_native:<block>:<kind> (colons) is a fallback kind the gate compares; a base from before the
    declaration (no 'Layer blocks' line) emits none, so it is noted and skipped, not failed."""
    kind = "layer_native:attention:mla_attention"
    declared = {"layer_declared": True}
    bad = _SmokeStub(
        [
            {**_arm_event("base", []), **declared},
            {**_arm_event("cand", [kind]), **declared},
        ]
    ).stage_smoke()
    assert kind in bad["fail"][0]
    skipped = _SmokeStub(
        [_arm_event("base", []), {**_arm_event("cand", [kind]), **declared}]
    ).stage_smoke()
    assert skipped["fail"] == [] and kind in skipped["nums"]["layer_native_skipped"]


def test_fallback_regex_accepts_colon_kinds():
    import re

    line = "Kernel fallback (layer_native:attention:mla_attention): x; using the upstream path"
    assert re.findall(r"Kernel fallback \(([\w:]+)\)", line) == [
        "layer_native:attention:mla_attention"
    ]


def test_smoke_does_not_blame_the_candidate_when_the_base_recorded_no_fallbacks():
    """A base arm from the reference cache carries no kernel_fallbacks key: unknown, not empty (FN gate 11-19 false positive)."""
    base = {"t": "arm", "arm": "base"}
    out = _SmokeStub(
        [base, _arm_event("cand", ["verify_max_rows_narrow"])]
    ).stage_smoke()
    assert out["fail"] == [] and "reference cache" in out["nums"]["inconclusive"]


class _RoundsSmokeStub(_SmokeStub):
    """stage_smoke over several rounds: {round: its capture events}."""

    def __init__(self, rounds):
        self.rounds_state = {r: {"capture": evs} for r, evs in rounds.items()}
        self.a = SimpleNamespace(engaged=[])


def test_smoke_passes_when_the_base_fell_back_on_the_same_kind_in_a_later_round():
    """j4: the candidate's round-0 tail-1 prompt took the stock GDN path; the base hit the same kind only in round 3 (a timing prompt)."""
    kind = "qwen4_gdn_prework"
    out = _RoundsSmokeStub(
        {
            0: [_arm_event("base", []), _arm_event("cand", [kind])],
            3: [_arm_event("base", [kind]), _arm_event("cand", [kind])],
        }
    ).stage_smoke()
    assert out["fail"] == []


def test_smoke_fails_on_a_candidate_only_kind_in_any_round():
    out = _RoundsSmokeStub(
        {
            0: [_arm_event("base", []), _arm_event("cand", [])],
            2: [_arm_event("base", []), _arm_event("cand", ["attn_prefill_header"])],
        }
    ).stage_smoke()
    assert "attn_prefill_header" in out["fail"][0]


def test_smoke_stays_inconclusive_when_no_base_round_recorded_fallbacks():
    out = _RoundsSmokeStub(
        {
            0: [{"t": "arm", "arm": "base"}, _arm_event("cand", ["x"])],
            1: [{"t": "arm", "arm": "base"}, _arm_event("cand", ["x"])],
        }
    ).stage_smoke()
    assert out["fail"] == [] and "reference cache" in out["nums"]["inconclusive"]


def test_a_short_lane_overrun_is_resubmitted_once_on_the_long_lane_not_a_failed_verdict(
    tmp_path, repo, monkeypatch
):
    """gpuq kills a short-lane job at its declared timeout (state "timeout", no complete record): ab resubmits it once, long lane, and logs it."""

    orig_wait = FakeGq.wait

    def killed_wait(self, jid):
        j = orig_wait(self, jid)
        if jid == "job0":
            j.d.update(state="timeout", rc=-2, timeout_s=300.0)
            j.state, j.rc = "timeout", -2
        return j

    monkeypatch.setattr(FakeGq, "wait", killed_wait)
    monkeypatch.setattr(
        abrun.Runner, "job_timeout_min", lambda self, *a, **k: (5.0, "test")
    )
    code, v, gq, rn = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics(80, 80.5, (0.01, -0.01, 0.0))},
        gq_kw={"incomplete": (0,)},
    )
    assert code == 0 and v["overall"] == "PASS", v
    assert (
        len(gq.submits) == 4
    )  # job0 killed, resubmitted once as job1, then rounds 2 and 3
    assert gq.submits[0]["kw"]["timeout_min"] == 5.0
    assert gq.submits[1]["kw"]["timeout_min"] >= 20.0


def test_a_timing_job_that_overruns_its_learned_timeout_is_resubmitted_with_the_fixed_estimate(
    tmp_path, repo, monkeypatch
):
    """review 8: a candidate that is genuinely slower overruns p95 x 1.3; that must reach a speed verdict, not end INFRA at the learned timeout."""
    orig_wait = FakeGq.wait

    def killed_wait(self, jid):
        j = orig_wait(self, jid)
        if jid == "job0":
            # long lane: not the short-lane rule
            j.d.update(state="timeout", rc=-2, timeout_s=3000.0)
            j.state, j.rc = "timeout", -2
        return j

    monkeypatch.setattr(FakeGq, "wait", killed_wait)
    monkeypatch.setattr(
        abrun.Runner,
        "job_timeout_min",
        lambda self, *a, **k: (
            50.0,
            "timing job, whole-job p95 1500 s x 1.3 over 4 runs",
        ),
    )
    code, v, gq, rn = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics(80, 80.5, (0.01, -0.01, 0.0))},
        gq_kw={"incomplete": (0,)},
    )
    assert code == 0 and v["overall"] == "PASS", v
    assert (
        gq.submits[0]["kw"]["timeout_min"] == 50.0
        and gq.submits[1]["kw"]["timeout_min"] >= 20.0
    )


def test_a_stage_whose_cells_were_all_not_applicable_is_inconclusive_never_pass_or_infra(
    tmp_path, repo, monkeypatch
):
    # 11-23 tiny-qwen3dense: every ab cell was N/A (tier:t2), smoke and apc read PASS and identity INFRA "capture file is missing"
    code, v, gq, rn = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture()},
        suite="smoke,identity",
    )
    for st in rn.rounds_state.values():
        for e in st["capture"] or []:
            if e["t"] == "cell":
                e["status"], e["reasons"] = "N/A", ["tier:t2 (tiny)"]
    for name in ("smoke", "identity"):
        for status in ("PASS", "INFRA"):
            r = rn.not_run_is_inconclusive(
                name, {"name": name, "status": status, "reasons": [], "numbers": {}}
            )
            assert r["status"] == "INCONCLUSIVE" and "all N/A" in r["reasons"][0]


def test_ab_smoke_and_identity_run_on_a_tiny_checkpoint():
    from yunshu_verify import coverage as cov

    by = {c.id: c for c in cov.load_specs()}
    assert by["ab_smoke"].cost == 1 and by["ab_identity"].cost == 1
    assert by["apc_hit_equals_cold"].cost == 1


def test_spec_stage_needs_no_checkpoint_on_the_host(tmp_path, repo, monkeypatch):
    """The M3 helper has no Qwen2.5-7B: the run must not look the checkpoint up (the gpuq memory reservation of an entry with no catalog
    mem_gb weighed it and a missing directory made exit 2)."""
    from yunshu_verify import session

    monkeypatch.delenv("M3_MODELS", raising=False)
    monkeypatch.setattr(session, "DEFAULT_MODEL_DIRS", ())
    code, v, gq, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"cand": "ngram", "base": "off"}},
    )
    assert code == 0, v.get("infra_error")


# -- engagement gate of a perf A/B (VERIFY-ROWS: both arms mtp, the change DFlash-only, 35 M5 minutes for an INCONCLUSIVE) ----
def test_a_perf_ab_whose_candidate_never_engaged_the_path_fails_before_any_pair(
    tmp_path, repo, monkeypatch
):
    class Gq(FakeGq):
        def submit(self, label, argv, **kw):
            jid = super().submit(label, argv, **kw)
            path = Path(kw["out"])
            if path.exists():
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                for r in rows:
                    if r["t"] == "arm":
                        r["log_matches"] = {}
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return jid

    monkeypatch.setattr(abrun, "resolve_model_dir", lambda entry, dirs: tmp_path)
    a = args(
        tmp_path, repo, base=str(repo), suite="smoke,speed", engaged=["spec:dflash"]
    )  # the fake's arms run mtp
    gq = Gq(
        {
            "capture": digest_capture(),
            "pairs": {"verdict": "PASS", "why": [], "rows": [ROW]},
        }
    )
    rn = abrun.Runner(a, gq=gq, log=lambda m: None, results=Path(a.results))
    code = rn.run()
    v = json.loads((rn.dir / "verdict.json").read_text())
    assert v["overall"] == "FAIL" and code == 1, v["overall"]
    speed = stage(v, "speed")
    assert speed["status"] == "FAIL" and "feature not engaged" in " ".join(
        speed["reasons"]
    )
    assert not any(
        "pairs" in str(s["label"]) or "speed" in str(s["label"]) for s in gq.submits
    ), [s["label"] for s in gq.submits]  # the paired-speed job was never submitted


def test_a_noisy_warm_ttft_names_the_cache_when_cached_tokens_varied_per_round(
    tmp_path, repo, monkeypatch
):
    """fv2-omni-ctx-1204 (an A/A): ttft_warm_s@32k swung -93% / +29% between rounds. The base arm's warm request hit 32767 tokens in two rounds and the 30720 grid checkpoint in the others
    (1.35 s against 0.09 s): the cache, not the process, varied. The INCONCLUSIVE reason says so."""

    def m(name, cid, rnd, n):
        if cid != "ab_speed_ttft_long":
            return []
        full = name == "cand" or rnd % 2 == 0
        return [
            {
                "name": "ttft_cold_s",
                "value": 12.4,
                "unit": "s",
                "n": 3,
                "noise": 0.0,
                "size": "32k",
            },
            {
                "name": "ttft_warm_s",
                "value": 0.094 if full else 1.35,
                "unit": "s",
                "n": 3,
                "noise": 0.0,
                "size": "32k",
                "cached_tokens": 32767 if full else 30720,
            },
        ]

    code, v, _, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {"capture": digest_capture(), "metrics": m},
        suite="speed_ttft_long",
    )
    reasons = " ".join(stage(v, "speed_ttft_long")["reasons"])
    assert (
        stage(v, "speed_ttft_long")["status"] == "INCONCLUSIVE"
        and "cached_tokens varied per round" in reasons
        and "30720" in reasons
    ), reasons


def test_resident_arms_get_the_same_pinned_prefix_cache_budget_unless_a_setting_names_one(
    tmp_path, repo, monkeypatch
):
    """fv2-aa-27b-1204: two resident 27B servers each sized their prefix cache for themselves alone (32 GiB auto, filling since C23): 117.7 GB peak against 92 declared, 33.7 GB of the job swapped, the A/A void.
    A resident two-arm run pins YUNSHU_APC_MEMORY_GB to the same value on both arms; an explicit --cand-env wins on its arm."""
    base = {
        "capture": digest_capture(),
        "pairs": {"verdict": "PASS", "why": [], "rows": [ROW]},
    }
    code, v, gq, _ = run_ab(tmp_path, repo, monkeypatch, base, suite="conc")
    spec = gq.submits[0]["spec"]
    assert spec["resident"] is True
    envs = [a["env"].get("YUNSHU_APC_MEMORY_GB") for a in spec["arms"]]
    assert envs == [str(abplan.APC_RESIDENT_GB)] * 2, envs
    code, v, gq, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        base,
        suite="conc",
        label="t2",
        cand_env=["YUNSHU_APC_MEMORY_GB=4"],
    )
    envs = {
        a["name"]: a["env"].get("YUNSHU_APC_MEMORY_GB")
        for a in gq.submits[0]["spec"]["arms"]
    }
    assert envs == {"base": str(abplan.APC_RESIDENT_GB), "cand": "4"}, envs


def test_a_resident_speed_job_declares_the_catalog_per_arm_memory_twice(
    tmp_path, repo, monkeypatch
):
    """fv2-aa-gm-1206: two resident gemma-4-e4b arms peaked at 74.7 GB against 52 declared (host swap 9.4 GB, the pairs void): the catalog reservation was the 23.7 GB of a job with no 12 GiB prefix cache.
    A catalog speed_mem_gb (measured per arm, pin included) is the floor of the declaration, twice for two resident arms."""
    base = {
        "capture": digest_capture(),
        "pairs": {"verdict": "PASS", "why": [], "rows": [ROW]},
    }
    code, v, gq, _ = run_ab(
        tmp_path, repo, monkeypatch, base, suite="conc", model="gemma-4-e4b-it-bf16"
    )
    assert gq.submits[0]["spec"]["resident"] is True
    assert gq.submits[0]["kw"]["mem_gb"] >= 2 * 38, gq.submits[0]["kw"]
