"""The streamed-giant speed profile (GLM-5.3, DeepSeek-V4: 100+ GB expert-streamed): one sample is 15-45 s, so the generic protocol fitted ONE group in its 1800 s
budget and every cell ended 'time budget' with 1 pair (three attempts each, ~100 and ~80 GPU-min, no interval)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from tests.support.verify_ab_support import BASE_SCRIPT, repo, run_ab, stage  # noqa: E402,F401,F811
from yunshu_verify import pairedspeed as ps  # noqa: E402
from yunshu_verify import session


def write_run(
    root: Path,
    name: str,
    model: str,
    blocks: int,
    chunk: int = 6,
    base=24.0,
    spread=0.0,
    wall=24.0,
):
    """A finished speed job: ``blocks`` residency blocks per workload, base ~ ``base`` tok/s, candidate shifted by ``spread`` percent per block."""
    d = root / name
    d.mkdir(parents=True)
    (d / "verdict.json").write_text(json.dumps({"model": model, "stages": []}))
    ev = [{"t": "plan", "chunk": chunk}, {"t": "arm", "arm": "base", "load_s": 40.0}]
    for w in ("decode:prose", "decode:code", "ttft_cold@1k"):
        for b in range(blocks):
            for i in range(chunk):
                v = (
                    base
                    * (1 + 0.02 * ((i % 3) - 1))
                    * (21.0 if w.startswith("ttft") else 1.0)
                )
                ev.append(
                    {
                        "t": "pair",
                        "workload": w,
                        "base": v,
                        "cand": v * (1 + spread * ((-1) ** b) / 100),
                        "wall_base_ms": wall * 1000,
                    }
                )
    (d / "speed.pairs.events.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in ev)
    )


def test_history_gives_the_cost_the_within_block_cv_and_the_block_spread(tmp_path):
    write_run(tmp_path, "a", "m", blocks=6, chunk=ps.STREAM_BLOCK, spread=3.0)
    h = ps.history_costs(tmp_path, "m")
    assert (
        h["decode:prose"]["wall_s"] == pytest.approx(24.0)
        and 1.0 < h["decode:prose"]["cv_pct"] < 3.0
    )
    assert h["decode:prose"]["sigma_g_pct"] > 3.0, (
        "six block deltas of +-3% alternate: a spread estimate"
    )
    assert h["_load_s"]["wall_s"] == 40.0
    write_run(tmp_path, "b", "other", blocks=2, chunk=ps.STREAM_BLOCK)
    assert "sigma_g_pct" not in ps.history_costs(tmp_path, "other")["decode:prose"], (
        "fewer than five block deltas are no spread estimate"
    )
    write_run(tmp_path, "c", "single", blocks=8, chunk=6, spread=9.0)
    assert "sigma_g_pct" not in ps.history_costs(tmp_path, "single")["decode:prose"], (
        "single-swap runs (first-loaded arm bias) are not the profile's noise"
    )
    assert ps.history_costs(tmp_path, "unknown-model") == {}


def test_the_plan_names_its_cells_groups_budget_and_the_mde_it_can_reach():
    plan = ps.streamed_plan({}, 2.0, [1024], allow_underpowered=True)
    # zh and cold 8K only through --ctx
    assert [w["tag"] or w["kind"] for w in plan["workloads"]] == [
        "prose",
        "code",
        "ttft_cold",
    ]
    assert plan["chunk"] == ps.STREAM_BLOCK and all(
        w["max_pairs"] == plan["groups"] * ps.STREAM_BLOCK for w in plan["workloads"]
    )
    assert (
        plan["underpowered"]
        and "NOT reachable" in plan["line"]
        and "prior sigma" in plan["line"]
        and "decode:prose" in plan["expected_mde"]
    )
    assert plan["budget_s"] <= ps.STREAM_BUDGET_CAP_S


def test_a_tolerance_the_budget_can_reach_is_planned_and_not_refused(tmp_path):
    """DeepSeek-like: CV 2%, cheap samples: the smallest group count within the tolerance fits the cap."""
    h = {
        "decode:prose": {"wall_s": 10.0, "cv_pct": 1.5},
        "decode:code": {"wall_s": 10.0, "cv_pct": 1.5},
        "ttft_cold@1k": {"wall_s": 10.0, "cv_pct": 1.0},
        "_load_s": {"wall_s": 20.0, "cv_pct": 0},
    }
    plan = ps.streamed_plan(h, 2.0, [1024])
    assert (
        not plan["underpowered"]
        and not plan["refused"]
        and ps.STREAM_MIN_GROUPS <= plan["groups"] <= ps.STREAM_MAX_GROUPS
    )
    assert (
        max(plan["expected_mde"][k] for k in ("decode:prose", "decode:code")) <= 2.0
        and "NOT reachable" not in plan["line"]
    )


def test_an_underpowered_plan_is_refused_unless_allowed_and_then_runs_the_stated_group_count():
    refused = ps.streamed_plan({}, 2.0, [1024])
    allowed = ps.streamed_plan({}, 2.0, [1024], allow_underpowered=True)
    assert (
        refused["refused"]
        and not allowed["refused"]
        and allowed["groups"] == ps.STREAM_GROUPS_RUN
    )


def test_more_history_blocks_or_a_looser_tolerance_change_the_groups_not_the_cells():
    loose = ps.streamed_plan({}, 8.0, [1024])
    assert not loose["underpowered"] and [
        w["tag"] or w["kind"] for w in loose["workloads"]
    ] == ["prose", "code", "ttft_cold"]
    with_8k = ps.streamed_plan({}, 8.0, [1024, 8192])
    assert [w["size"] for w in with_8k["workloads"] if w["kind"] == "ttft_cold"] == [
        1024,
        8192,
    ]


def test_the_speed_stage_of_a_streamed_model_uses_the_profile_and_states_the_plan(
    tmp_path, repo, monkeypatch
):  # noqa: F811
    real = session.catalog_entry
    monkeypatch.setattr(
        session, "catalog_entry", lambda m: {**real(m), "streamed_giant": True}
    )
    monkeypatch.setattr("yunshu_verify.abrun.catalog_entry", session.catalog_entry)
    monkeypatch.setattr(
        __import__("yunshu_verify.abrun", fromlist=["x"]).Runner,
        "resident",
        lambda self: False,
    )
    code, v, gq, _ = run_ab(
        tmp_path / "s",
        repo,
        monkeypatch,
        BASE_SCRIPT,
        suite="speed",
        allow_underpowered=True,
    )
    spec = gq.submits[0]["spec"]
    assert spec["chunk"] == ps.STREAM_BLOCK and [
        w["kind"] for w in spec["workloads"]
    ] == ["decode", "decode", "ttft_cold"]
    assert spec["resident"] is False and spec["budget_s"] >= 3600
    plan = stage(v, "speed")["numbers"]["streamed_plan"]
    assert plan["groups"] == ps.STREAM_GROUPS_RUN and "streamed profile" in plan["line"]


def test_the_speed_stage_refuses_an_underpowered_streamed_plan_without_the_flag(
    tmp_path, repo, monkeypatch
):  # noqa: F811
    real = session.catalog_entry
    monkeypatch.setattr(
        session, "catalog_entry", lambda m: {**real(m), "streamed_giant": True}
    )
    monkeypatch.setattr("yunshu_verify.abrun.catalog_entry", session.catalog_entry)
    monkeypatch.setattr(
        __import__("yunshu_verify.abrun", fromlist=["x"]).Runner,
        "resident",
        lambda self: False,
    )
    code, v, gq, _ = run_ab(
        tmp_path / "r", repo, monkeypatch, BASE_SCRIPT, suite="speed"
    )
    assert (
        gq.submits == []
        and "allow-underpowered" in (v["infra_error"] or "")
        and v["overall"] == "INFRA_ERROR"
    )


def test_glm_and_deepseek_declare_the_profile_and_nothing_else_does():
    from yunshu_verify.sources.models import load_catalog

    assert sorted(r["id"] for r in load_catalog() if r.get("streamed_giant")) == [
        "deepseek-v4-flash",
        "glm-5.3",
    ]


def write_residency_run(
    root: Path,
    name: str,
    model: str,
    residencies: int = 8,
    per: int = 6,
    sd: float = 8.0,
    base=92.0,
):
    """A resident speed run with ``residencies`` server residencies: each residency pair's candidate-over-base delta is drawn from an alternating +-``sd`` pattern."""
    d = root / name
    d.mkdir(parents=True)
    (d / "verdict.json").write_text(json.dumps({"model": model, "stages": []}))
    ev = [{"t": "plan", "chunk": 1}]
    for w in ("decode:prose", "decode:code", "ttft_warm@8k"):
        for r in range(residencies):
            shift = sd * (1 if r % 2 == 0 else -1) * (1 + 0.1 * (r % 3))
            for i in range(per):
                v = base * (1 + 0.01 * ((i % 3) - 1))
                ev.append(
                    {
                        "t": "pair",
                        "workload": w,
                        "base": v,
                        "cand": v * (1 + shift / 100),
                        "residency": r,
                        "wall_base_ms": 1500.0,
                    }
                )
    (d / "speed.pairs.events.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in ev)
    )


def test_the_residency_sigma_comes_from_the_deltas_between_processes(tmp_path):
    write_residency_run(tmp_path, "a", "omni", residencies=8, sd=8.0)
    sg = ps.history_residency_sigma(tmp_path, "omni")
    assert 6.0 < sg["decode:prose"]["sigma_pct"] < 10.0 and sg["decode:prose"]["n"] == 8
    write_residency_run(tmp_path, "b", "short", residencies=2)
    assert ps.history_residency_sigma(tmp_path, "short") == {}, (
        "fewer than four residencies are no cluster estimate"
    )
    assert ps.history_residency_sigma(tmp_path, "nobody") == {}


def test_the_residency_plan_counts_processes_states_its_mde_and_refuses_what_the_cap_cannot_reach():
    sigma = {
        "decode:prose": {"sigma_pct": 6.0, "n": 12},
        "decode:code": {"sigma_pct": 11.0, "n": 12},
    }
    tight = ps.residency_plan({}, sigma, 2.0)
    assert (
        tight["refused"]
        and tight["underpowered"]
        and "NOT reachable" in tight["line"]
        and tight["budget_s"] <= ps.RESIDENCY_BUDGET_CAP_S + 120
    )
    allowed = ps.residency_plan({}, sigma, 2.0, allow_underpowered=True)
    assert (
        not allowed["refused"]
        and allowed["residencies"] % 2 == 0
        and allowed["residencies"] >= ps.RESIDENCY_MIN
    )
    assert all(
        w["max_pairs"] == allowed["residencies"] * ps.RESIDENCY_BLOCK
        for w in allowed["workloads"]
    )
    assert [w["tag"] or w["kind"] for w in allowed["workloads"]] == [
        "prose",
        "code",
        "ttft_warm",
    ]
    loose = ps.residency_plan({}, sigma, 9.0)
    assert (
        not loose["underpowered"]
        and loose["residencies"] < allowed["residencies"]
        and loose["expected_mde"]["decode:code"] <= 9.0
    )


def test_a_quiet_model_needs_few_residencies():
    sigma = {
        "decode:prose": {"sigma_pct": 0.5, "n": 12},
        "decode:code": {"sigma_pct": 0.6, "n": 12},
    }
    plan = ps.residency_plan({}, sigma, 2.0)
    assert not plan["underpowered"] and plan["residencies"] == ps.RESIDENCY_MIN, (
        "a 27B-like process variance reaches 2% at the minimum count"
    )


def test_the_prior_sigma_is_named_when_the_model_has_no_history():
    plan = ps.residency_plan({}, {}, 5.0, allow_underpowered=True)
    assert "prior process sigma" in plan["line"]


def test_the_speed_stage_of_a_residency_model_uses_the_profile(
    tmp_path, repo, monkeypatch
):  # noqa: F811
    from yunshu_verify import abrun

    real = session.catalog_entry
    monkeypatch.setattr(
        session, "catalog_entry", lambda m: {**real(m), "speed_profile": "residencies"}
    )
    monkeypatch.setattr("yunshu_verify.abrun.catalog_entry", session.catalog_entry)
    monkeypatch.setattr(abrun.Runner, "resident", lambda self: True)
    code, v, gq, _ = run_ab(
        tmp_path / "a",
        repo,
        monkeypatch,
        BASE_SCRIPT,
        suite="speed",
        allow_underpowered=True,
    )
    spec = gq.submits[0]["spec"]
    plan = stage(v, "speed")["numbers"]["residency_plan"]
    assert (
        spec["residencies"] == plan["residencies"]
        and spec["resident"] is True
        and "many-residencies profile" in plan["line"]
    )
    assert [w["tag"] or w["kind"] for w in spec["workloads"]] == [
        "prose",
        "code",
        "ttft_warm",
    ]
    code, v, gq, _ = run_ab(
        tmp_path / "b", repo, monkeypatch, BASE_SCRIPT, suite="speed"
    )
    assert gq.submits == [] and "allow-underpowered" in (v["infra_error"] or "")


def test_only_omni_declares_the_residency_profile():
    from yunshu_verify.sources.models import load_catalog

    assert [
        r["id"] for r in load_catalog() if r.get("speed_profile") == "residencies"
    ] == ["qwen3-omni-30b-a3b-instruct-4bit"]
