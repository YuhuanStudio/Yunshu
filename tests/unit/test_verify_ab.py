"""`yunshu-verify ab` with a fake queue: the statistics, the capture comparison, the retry and the fail-closed paths.

Each test plays the worker through a scripted ``FakeGq`` (it writes the events the arm sessions would), so no model or GPU is
involved. Negative controls: a noisy pair is INCONCLUSIVE, a real regression FAILs, a digest mismatch FAILs, a contended round is
rerun (and rejected for good when it stays contended), a missing capture is INFRA, and an unported stage is refused.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import ab, abrun  # noqa: E402

MODEL = "qwen3.5-9b-mlx-4bit"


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
    log = "VLM batch runner: x draft=off\nVLM batch runner: y draft=mtp depth=2\n"
    assert ab.engaged_spec_mode(log) == "mtp"
    assert ab.engaged_spec_mode("nothing") is None


def test_engaged_spec_mode_reads_generic_layer_row_drafters():
    for mode in ("ngram", "head", "draftlm", "assistant"):
        log = f"VLM batch runner: apc=off draft={mode} block=default verify_kernels=off kv=bf16\n"
        assert ab.engaged_spec_mode(log) == mode
    assert ab.engaged_spec_mode("VLM batch runner: draft=assistantx") is None


def test_suites_refuse_unported_stages():
    assert ab.parse_suite("quick")[1] == ["identity", "apc", "kld", "speed"]
    assert ab.parse_suite("identity,speed")[1] == ["identity", "speed"]
    assert ab.parse_suite("long-speed")[1] == ["speed_long"]
    with pytest.raises(ValueError, match="not ported"):
        ab.parse_suite("probe")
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
    r0 = abrun.arm_plan(["identity", "apc", "kld", "speed"], 0, spec_off=True)
    assert [a["name"] for a in r0] == ["base", "cand", "candoff"]
    cand = next(a for a in r0 if a["name"] == "cand")
    assert cand["cells"] == [
        "ab_identity",
        "apc_hit_equals_cold",
        "ab_kld",
        "ab_speed_ttft",
        "ab_speed_decode",
    ]
    assert next(a for a in r0 if a["name"] == "candoff")["only_if_cand_spec_on"]
    r1 = abrun.arm_plan(["identity", "apc", "kld", "speed"], 1, spec_off=True)
    assert [a["name"] for a in r1] == ["cand", "base"]
    assert all(c.startswith("ab_speed") for a in r1 for c in a["cells"])


# -- the run with a scripted queue ------------------------------------------------------------------------------------------
GSPEC_CAPTURES = ("ab_gspec_identity", "ab_gspec_concurrent_identity")


class FakeGq:
    """submit() plays the job: the events (and capture files) the arm sessions of that round would have written."""

    def __init__(self, script, *, contended=(), paused=(), incomplete=()):
        self.script, self.contended, self.paused, self.incomplete = (
            script,
            set(contended),
            set(paused),
            set(incomplete),
        )
        self.submits: list[dict] = []
        self.flags: dict[str, tuple[bool, bool]] = {}

    def submit(self, label, argv, **kw):
        spec = json.loads(Path(argv[argv.index("--spec") + 1]).read_text())
        n = len(self.submits)
        self.submits.append({"label": label, "spec": spec, "kw": kw})
        jid = f"job{n}"
        self.flags[jid] = (n in self.contended, n in self.paused)
        ev = Path(kw["out"])
        rows = []
        cap = Path(spec["capture_dir"])
        cap.mkdir(parents=True, exist_ok=True)
        rnd = spec["round"]
        for arm in spec["arms"]:
            name = arm["name"]
            mode = self.script.get("mode", {}).get(
                name, "mtp" if name != "candoff" else "off"
            )
            tag = {"arm": name, "round": rnd}
            variant = f"{name}.r{rnd}"
            for cid in arm["cells"]:
                status, reasons = self.script.get("status", {}).get(
                    (name, cid), ("PASS", [])
                )
                rows.append(
                    {
                        "t": "cell",
                        "run_id": spec["run_id"],
                        "cell_id": cid,
                        "session_id": "s",
                        "model": spec["model"],
                        "variant": variant,
                        "status": status,
                        "wall_s": 1.0,
                        "probes_json": self.script.get("probes", lambda *a: {})(
                            name, cid, rnd
                        ),
                        "reasons": reasons,
                        **tag,
                    }
                )
                if cid in ("ab_identity", "ab_kld", *GSPEC_CAPTURES):
                    (cap / f"{name}.{cid}.json").write_text(
                        json.dumps(self.script["capture"](name, cid))
                    )
                for m in self.script.get("metrics", lambda *a: [])(name, cid, rnd, n):
                    rows.append(
                        {
                            "t": "metric",
                            "run_id": spec["run_id"],
                            "cell_id": cid,
                            "kind": "timing",
                            **m,
                            **tag,
                        }
                    )
            rows.append({"t": "arm", "engaged_spec_mode": mode, **tag})
        if n not in self.incomplete:
            rows.append({"t": "complete", "complete": True, "run_id": spec["run_id"]})
        with ev.open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return jid

    def wait(self, jid):
        cont, paused = self.flags[jid]
        d = {
            "id": jid,
            "state": "done",
            "rc": 0,
            "started": 1000.0,
            "ended": 1060.0,
            "pauses": [[1010.0, 1020.0]] if paused else [],
            "contended": cont,
        }
        return SimpleNamespace(id=jid, d=d, state="done", rc=0, contended=cont)

    def log_tail(self, jid, n=6):
        return "(log)"

    def reprioritize(self, jid, p):
        return True


GSPEC_PROMPTS = {
    "ab_gspec_identity": ("copy_code", "copy_zh", "facts_2k"),
    "ab_gspec_concurrent_identity": ("copy_code", "copy_zh", "copy_list", "facts_1k"),
}


def spec_for(name, prompt):
    """Summed x_yunshu counters of one prompt: the spec-on arm drafted and accepted, the spec-off arm and base drafted nothing."""
    on = name == "cand"
    return {
        "responses": 1,
        "missing": 0,
        "mode": "ngram" if on else None,
        "drafted": 9 if on else 0,
        "accepted": 6 if on else 0,
    }


def speed_probes(name, cid, rnd):
    """The cell result's evidence of the gspec speed cell: per-prompt counters of the arm."""
    if cid == "ab_gspec_speed_decode":
        return {"spec": {p: spec_for(name, p) for p in ("copy_code", "copy_prose")}}
    return {}


def digest_capture(drift=False, off=False, spec=spec_for):
    def cap(name, cid):
        if cid == "ab_kld":
            return {
                "w": [
                    {
                        "token_id": 1,
                        "logprob": -0.5,
                        "top_logprobs": [
                            {"token_id": 1, "logprob": -0.5},
                            {"token_id": 2, "logprob": -1.5},
                        ],
                    }
                ]
                * 5
            }
        tok = ["a", "b", "c"]
        if name == "cand" and drift:
            tok = ["a", "X", "c"]
        item = {
            "digest": "".join(tok),
            "n": 3,
            "prompt_tokens": 10,
            "tokens": tok,
            "logprobs": [-1.0, -2.0, -3.0],
        }
        if cid in GSPEC_PROMPTS:  # every prompt of a gspec cell reports its own counters
            return {n: {**item, "spec": spec(name, n)} for n in GSPEC_PROMPTS[cid]}
        return {"p": item}

    return cap


def metrics(base_decode=80.0, cand_decode=80.0, jitter=(0.0, 0.0, 0.0), ttft=1.0):
    def m(name, cid, rnd, n):
        if cid in ("ab_speed_decode", "ab_gspec_speed_decode"):
            v = (base_decode if name == "base" else cand_decode) * (
                1 + jitter[rnd % 3] * (1 if name == "cand" else 0)
            )
            return [
                {
                    "name": "decode_tps_prose",
                    "value": v,
                    "unit": "tok/s",
                    "n": 2,
                    "noise": 0.0,
                }
            ]
        if cid == "ab_speed_ttft":
            return [
                {
                    "name": "ttft_cold_s",
                    "value": ttft,
                    "unit": "s",
                    "n": 2,
                    "noise": 0.0,
                    "ctx": 1000 + (n % 3), "size": 70,
                }
            ]
        return []

    return m


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()

    def run(*a):
        return subprocess.run(["git", *a], cwd=r, check=True, capture_output=True, text=True)

    run("init", "-q")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    (r / "f").write_text("1")
    run("add", "f")
    run("commit", "-qm", "one")
    (r / "f").write_text("2")
    run("commit", "-qam", "two")
    return r


def args(tmp_path, repo, **kw):
    d = dict(
        base="HEAD",
        cand=str(repo),
        model=MODEL,
        suite="quick",
        quick=False,
        label="t",
        env=[],
        cand_env=[],
        base_env=[],
        reps=3,
        speed_tol=None,
        ctx=None,
        no_spec_off=False,
        base_not_ancestor_ok=True,
        priority=3,
        budget_min=None,
        detach=False,
        models_dir=None,
        results=str(tmp_path / "res"),
        no_snapshot=True,
    )
    d.update(kw)
    return SimpleNamespace(**d)


def run_ab(tmp_path, repo, monkeypatch, script, gq_kw=None, **kw):
    r = repo
    a = args(
        tmp_path, repo, base=str(r), **kw
    )  # both arms the same checkout: the fake decides what each arm "measured"
    monkeypatch.setattr(abrun, "resolve_model_dir", lambda entry, dirs: tmp_path)
    gq = FakeGq(script, **(gq_kw or {}))
    rn = abrun.Runner(a, gq=gq, log=lambda m: None, results=Path(a.results))
    code = rn.run()
    v = json.loads((rn.dir / "verdict.json").read_text())
    return code, v, gq, rn


def stage(v, name):
    return next(s for s in v["stages"] if s["name"] == name)


BASE_SCRIPT = {"capture": digest_capture()}


def test_clean_pair_passes_and_lands_in_the_store(tmp_path, repo, monkeypatch):
    code, v, gq, rn = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "metrics": metrics(80, 80.5, (0.01, -0.01, 0.0))},
    )
    assert code == 0 and v["overall"] == "PASS", v
    assert [s["status"] for s in v["stages"]] == ["PASS"] * 4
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
    sp = stage(v, "speed")
    assert code == 1 and sp["status"] == "FAIL", sp
    assert sp["numbers"]["confirmation"]["confirmed_verdict"] == "regression"
    assert len(gq.submits) == 3 + ab.CONFIRM_ROUNDS
    assert all(
        c.startswith("ab_speed_decode")
        for a in gq.submits[-1]["spec"]["arms"]
        for c in a["cells"]
    )  # only the regressing cell reruns


def test_stalled_round_regression_is_cleared_by_confirmation(
    tmp_path, repo, monkeypatch
):
    # rounds 0-2: cand looks 9 % slower in two of three rounds; the two extra rounds are clean -> neutral by the robust statistic
    def m(name, cid, rnd, n):
        if cid != "ab_speed_decode":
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
    sp = stage(v, "speed")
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
    assert "noise" in stage(v, "speed")["reasons"][0]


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
        "YUNSHU_VLM_DRAFT": "mtp",
        "YUNSHU_KV_PRECISION": "int8",
    }
    out = abrun.spec_off_env(env)
    assert "YUNSHU_DRAFT_MODEL" not in out and "YUNSHU_GEMMA4_ASSISTANT" not in out
    assert out["YUNSHU_VLM_DRAFT"] == "off" and out["YUNSHU_GENERIC_HEAD"] == "off"
    assert out["YUNSHU_NGRAM_DEFAULT"] == "0" and out["YUNSHU_KV_PRECISION"] == "int8"


def test_candoff_arm_is_built_with_the_spec_off_env():
    fake = SimpleNamespace(
        env={"YUNSHU_DRAFT_MODEL": "/d"},
        cand_env={"YUNSHU_NGRAM_DEFAULT": "1"},
        base_env={},
        base=SimpleNamespace(path=Path("/b")),
        cand=SimpleNamespace(path=Path("/c")),
    )
    spec = abrun.Runner.arm_spec(fake, {"name": "candoff", "cells": []})
    assert "YUNSHU_DRAFT_MODEL" not in spec["env"]
    assert spec["env"]["YUNSHU_NGRAM_DEFAULT"] == "0"
    assert spec["env"]["YUNSHU_VLM_DRAFT"] == "off"


def test_declared_drafter_that_never_engages_fails_identity(tmp_path, repo, monkeypatch):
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
    assert "declares a drafter" in st["reasons"][0] and "YUNSHU_NGRAM_DEFAULT=1" in st["reasons"][0]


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
    assert code == 1 and "speculative mode" in stage(v, "identity")["reasons"][0]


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
        and "timing not trusted" in " ".join(stage(v, "speed")["reasons"])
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
    assert "other parameters" in capsys.readouterr().out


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
    a = args(tmp_path, repo, base=str(repo), suite="smoke")
    assert (
        abrun.Runner(
            a, gq=FakeGq({}), log=lambda m: None, results=Path(a.results)
        ).run()
        == 2
    )
    assert "not ported" in capsys.readouterr().out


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
    } >= {"ab_identity", "ab_speed_decode"}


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
        ("nemotron-3-nano-omni-30b-a3b-4bit", "Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit"),
        ("gemma-4-e2b-it-4bit", "gemma-4-e2b-it-4bit"),
    ):
        e = catalog_entry(mid)
        assert e["dir"] == d and "chat" in e["traits"], mid
        assert e["cand_env"] == ["YUNSHU_NGRAM_DEFAULT=1"], mid
    assert catalog_entry("qwen2.5-7b-instruct-4bit")["engine"] == "LLM"
    assert "ESTREAM F3" in catalog_entry("deepseek-v4-flash")["blocked_env"][0]
    ids = {e.pattern for e in coverage.load_exclusions()}
    assert "setting:YUNSHU_GENERIC_HEAD=*" in ids
    assert not {
        "feature:copy_rounds@generic",
        "feature:spec_under_concurrency@generic",
        "feature:draft_family_coverage@generic",
    } & ids
    cov = {c for sp in coverage.load_specs() for c in sp.covers}
    assert {
        "feature:copy_rounds@generic",
        "feature:spec_under_concurrency@generic",
        "feature:draft_family_coverage@generic",
    } <= cov


def spec_run(tmp_path, repo, monkeypatch, script, model="qwen2.5-7b-instruct-4bit", **kw):
    script = {"metrics": metrics(), "probes": speed_probes, **script}
    return run_ab(
        tmp_path, repo, monkeypatch, script, model=model, suite="spec", reps=2, **kw
    )


def test_spec_stage_arms_the_candidate_with_the_catalog_env(tmp_path, repo, monkeypatch):
    code, v, gq, _ = spec_run(
        tmp_path, repo, monkeypatch, {**BASE_SCRIPT, "mode": {"cand": "ngram", "base": "off"}}
    )
    assert code == 0, v
    assert stage(v, "gspec_identity")["status"] == "PASS"
    assert {a["name"] for a in gq.submits[0]["spec"]["arms"]} == {"base", "cand", "candoff"}
    arms = {a["name"]: a["env"] for s in gq.submits for a in s["spec"]["arms"]}
    assert arms["cand"]["YUNSHU_NGRAM_DEFAULT"] == "1"
    assert "YUNSHU_NGRAM_DEFAULT" not in arms["base"]
    assert arms["candoff"]["YUNSHU_NGRAM_DEFAULT"] == "0"
    assert "base_vs_cand" in stage(v, "gspec_identity")["numbers"]
    assert stage(v, "gspec_identity")["numbers"]["base_vs_cand"]["compared"] == 3 + 4  # both cells' prompts


def test_spec_identity_fails_when_the_drafter_never_engages(tmp_path, repo, monkeypatch):
    code, v, _, _ = spec_run(
        tmp_path, repo, monkeypatch, {**BASE_SCRIPT, "mode": {"cand": "off", "base": "off"}}
    )
    st = stage(v, "gspec_identity")
    assert code == 1 and st["status"] == "FAIL" and "spec on was not tested" in st["reasons"][0]


def test_spec_identity_names_the_cell_of_a_spec_off_mismatch(tmp_path, repo, monkeypatch):
    def cap(name, cid):
        out = digest_capture()(name, cid)
        if name == "candoff" and cid == "ab_gspec_concurrent_identity":
            out["copy_code"]["logprobs"] = [-1.0, -2.0, -3.0000001]
        return out

    code, v, _, _ = spec_run(
        tmp_path, repo, monkeypatch, {"capture": cap, "mode": {"cand": "ngram", "base": "off"}}
    )
    r = " ".join(stage(v, "gspec_identity")["reasons"])
    assert code == 1 and "spec on != spec off" in r and "ab_gspec_concurrent_identity" in r


def test_spec_identity_base_mismatch_fails_even_with_another_mode(tmp_path, repo, monkeypatch):
    def cap(name, cid):
        return digest_capture(drift=True)(name, cid)

    code, v, _, _ = spec_run(
        tmp_path, repo, monkeypatch, {"capture": cap, "mode": {"cand": "ngram", "base": "off"}}
    )
    assert "base != cand" in " ".join(stage(v, "gspec_identity")["reasons"])


def test_spec_stages_refuse_mixing_blocked_head_and_no_spec_off(tmp_path, repo, monkeypatch, capsys):
    for extra, msg in (
        (dict(model="deepseek-v4-flash", cand_env=["YUNSHU_GENERIC_HEAD=on"]), "ESTREAM F3"),
        (dict(no_spec_off=True), "needs the spec-off arm"),
        (dict(suite="identity,gspec_speed"), "run alone"),
    ):
        a = args(tmp_path, repo, base=str(repo), **{"suite": "spec", "model": "qwen2.5-7b-instruct-4bit", **extra})
        monkeypatch.setattr(abrun, "resolve_model_dir", lambda entry, dirs: tmp_path)
        rn = abrun.Runner(a, gq=FakeGq(BASE_SCRIPT), log=lambda m: None, results=Path(a.results))
        assert rn.setup() == 2 and msg in capsys.readouterr().out


def test_a_separate_draft_model_lifts_the_blocked_head_setting(tmp_path, repo, monkeypatch, capsys):
    a = args(
        tmp_path,
        repo,
        base=str(repo),
        suite="spec",
        model="deepseek-v4-flash",
        cand_env=["YUNSHU_GENERIC_HEAD=default", "YUNSHU_DRAFT_MODEL=/d/speculator"],
    )
    monkeypatch.setattr(abrun, "resolve_model_dir", lambda entry, dirs: tmp_path)
    rn = abrun.Runner(a, gq=FakeGq(BASE_SCRIPT), log=lambda m: None, results=Path(a.results))
    rn.setup()
    assert "ESTREAM F3" not in capsys.readouterr().out


def test_spec_speed_stage_passes_and_catches_a_regression(tmp_path, repo, monkeypatch):
    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"cand": "ngram", "base": "off"}, "metrics": metrics(cand_decode=120.0)},
    )
    assert stage(v, "gspec_speed")["status"] == "PASS"
    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"cand": "ngram", "base": "off"}, "metrics": metrics(cand_decode=60.0)},
        label="slow",
    )
    assert stage(v, "gspec_speed")["status"] == "FAIL"


def test_spec_counters_pass_and_land_in_the_verdict_numbers(tmp_path, repo, monkeypatch):
    code, v, _, rn = spec_run(tmp_path, repo, monkeypatch, {**BASE_SCRIPT, "mode": {"cand": "ngram", "base": "off"}})
    assert code == 0, v
    ident = stage(v, "gspec_identity")["numbers"]["spec"]
    assert ident["cand"]["ab_gspec_identity"]["copy_code"] == {"drafted": 9, "accepted": 6, "accept_rate": 0.667}
    assert ident["candoff"]["ab_gspec_concurrent_identity"]["copy_list"]["drafted"] == 0
    assert stage(v, "gspec_speed")["numbers"]["spec"]["cand"]["ab_gspec_speed_decode"]["copy_prose"]["accepted"] > 0
    md = (rn.dir / "verdict.md").read_text()
    assert "cand ab_gspec_identity/copy_code drafted 9 accepted 6 (rate 0.667)" in md
    assert "cand ab_gspec_speed_decode/copy_code drafted" in md


def test_cand_that_never_drafts_fails_the_identity_stage_naming_the_prompt(tmp_path, repo, monkeypatch):
    def never(name, prompt):
        return {**spec_for(name, prompt), "drafted": 0, "accepted": 0} if name == "cand" else spec_for(name, prompt)

    code, v, _, _ = spec_run(
        tmp_path, repo, monkeypatch, {"capture": digest_capture(spec=never), "mode": {"cand": "ngram", "base": "off"}}
    )
    st = stage(v, "gspec_identity")
    assert code == 1 and st["status"] == "FAIL"
    r = " ".join(st["reasons"])
    assert "copy_code: drafter engaged by label but never drafted/accepted (drafted 0, accepted 0)" in r
    assert "copy_zh: drafter engaged by label but never drafted/accepted" in r
    assert "facts_2k" not in r  # only the copy prompts must draft


def test_cand_that_drafts_but_never_accepts_fails(tmp_path, repo, monkeypatch):
    def drafts_only(name, prompt):
        return {**spec_for(name, prompt), "accepted": 0} if name == "cand" else spec_for(name, prompt)

    code, v, _, _ = spec_run(
        tmp_path, repo, monkeypatch, {"capture": digest_capture(spec=drafts_only), "mode": {"cand": "ngram", "base": "off"}}
    )
    assert code == 1 and "drafter engaged by label but never drafted/accepted" in " ".join(stage(v, "gspec_identity")["reasons"])


def test_candoff_that_drafts_fails_the_identity_stage(tmp_path, repo, monkeypatch):
    def leaks(name, prompt):
        return {**spec_for(name, prompt), "drafted": 4} if name == "candoff" else spec_for(name, prompt)

    code, v, _, _ = spec_run(
        tmp_path, repo, monkeypatch, {"capture": digest_capture(spec=leaks), "mode": {"cand": "ngram", "base": "off"}}
    )
    r = " ".join(stage(v, "gspec_identity")["reasons"])
    assert code == 1 and "spec-off arm drafted 4 tokens (must be 0)" in r


@pytest.mark.parametrize("missing", ["absent", "partial"])
def test_missing_counters_fail_closed_in_the_identity_stage(tmp_path, repo, monkeypatch, missing):
    def gone(name, prompt):
        if name != "cand":
            return spec_for(name, prompt)
        return None if missing == "absent" else {**spec_for(name, prompt), "missing": 1}

    code, v, _, _ = spec_run(
        tmp_path, repo, monkeypatch, {"capture": digest_capture(spec=gone), "mode": {"cand": "ngram", "base": "off"}}
    )
    st = stage(v, "gspec_identity")
    assert code == 1 and st["status"] == "FAIL"
    assert "no speculation counters in the response" in " ".join(st["reasons"])


def test_speed_stage_fails_when_the_spec_on_arm_never_drafts(tmp_path, repo, monkeypatch):
    def probes(name, cid, rnd):
        if cid == "ab_gspec_speed_decode" and name == "cand":
            return {"spec": {p: {**spec_for(name, p), "drafted": 0, "accepted": 0} for p in ("copy_code", "copy_prose")}}
        return speed_probes(name, cid, rnd)

    code, v, _, _ = spec_run(
        tmp_path, repo, monkeypatch, {**BASE_SCRIPT, "mode": {"cand": "ngram", "base": "off"}, "probes": probes}
    )
    st = stage(v, "gspec_speed")
    assert code == 1 and st["status"] == "FAIL"
    assert "copy_code: drafter engaged by label but never drafted/accepted" in " ".join(st["reasons"])


def test_speed_stage_fails_closed_without_any_counters(tmp_path, repo, monkeypatch):
    code, v, _, _ = spec_run(
        tmp_path,
        repo,
        monkeypatch,
        {**BASE_SCRIPT, "mode": {"cand": "ngram", "base": "off"}, "probes": lambda *a: {}},
    )
    st = stage(v, "gspec_speed")
    assert code == 1 and st["status"] == "FAIL"
    assert "no speculation counters in the response" in " ".join(st["reasons"])


def test_golden_concurrent_digest_must_equal_solo(monkeypatch):
    from yunshu_verify.executors import Fail, golden

    prompts = [{"name": f"p{i}", "text": f"q{i}"} for i in range(3)]
    cell = SimpleNamespace(params={"mode": "digest", "concurrent": True, "prompt": prompts, "max_tokens": 4})
    calls: list[str] = []

    def fake(ctx, it, p, extra):
        calls.append(it["name"])
        bad = ctx == "bad" and len(calls) > 3 and it["name"] == "p1"
        return {"digest": "X" if bad else it["name"], "n": 1, "prompt_tokens": 1, "tokens": ["t"], "logprobs": [0.0], "spec": {}}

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
            SimpleNamespace(params={"mode": "logprobs", "concurrent": True, "window": prompts, "k": 1, "max_kld": 1, "min_top1": 1})
        )
