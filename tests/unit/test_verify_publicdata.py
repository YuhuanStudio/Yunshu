"""Public benchmark data: a number is published only when every clause of the public bar holds, and carries its method and repro command."""

from __future__ import annotations

from yunshu_verify import publicdata
from yunshu_verify.store import ResultStore, runs

CLEAN = {
    "macos": "27",
    "chip": "M5",
    "mem_gb": 128,
    "power": "AC",
    "thermal": "nominal",
    "load1": 1.0,
    "mlx": "0.3",
    "mlx_lm": "0.3",
    "mlx_vlm": "0.3",
}


def v(
    rid, *, n=20, mde=1.0, verdict="ok", dirty=False, overall="PASS", protocol="paired"
):
    pair = {"metric": "decode:prose", "n_pairs": n, "verdict": verdict, "delta_pct": 0.2, "ci_pct": [-mde, mde], "mde_pct": mde, "tol_pct": 2.0, "base_median": 78.0, "cand_median": 78.2, "unit": "tok/s"}  # fmt: skip
    numbers = {"pairs": [pair], "resident": True} if protocol == "paired" else {"cells": [{"metric": "decode:prose", "base_median": 78, "cand_median": 78.2, "delta_pct": 0.2, "noise_pct": 1, "n": 4, "verdict": "neutral"}], "tol_pct": 2}  # fmt: skip
    return {"run_id": rid, "label": rid, "model": "qwen3.8-27b", "suite": "speed", "base": {"commit": "b" * 40}, "cand": {"commit": "c" * 40, "dirty": dirty},
            "overall": overall, "started": 1.0, "ended": 2.0, "cand_env": {"YUNSHU_X": "1"}, "stages": [{"name": "speed", "status": "PASS", "reasons": [], "numbers": numbers}]}  # fmt: skip


def put(st, rid, env=CLEAN, source="live", **kw):
    runs.ingest_ab(st.db, v(rid, **kw), env=env, env_source=source)


def test_a_clean_paired_run_is_published_with_method_and_a_repro_command(tmp_path):
    st = ResultStore(tmp_path)
    put(st, "good")
    d = publicdata.build(st.db)
    assert len(d["numbers"]) == 1 and d["excluded"] == {}
    n = d["numbers"][0]
    assert (
        n["candidate"]["median"] == 78.2
        and n["pairs"] == 20
        and n["environment"]["mlx"] == "0.3"
    )
    assert "interleaved" in n["method"] or "ABBA" in n["method"]
    assert (
        n["repro"].startswith("yunshu-verify ab --base " + "b" * 12)
        and "--cand-env YUNSHU_X=1" in n["repro"]
    )


def test_each_clause_of_the_bar_excludes_and_names_its_reason(tmp_path):
    st = ResultStore(tmp_path)
    put(st, "few", n=4)
    put(st, "wide", mde=5.0)
    put(st, "undecided", verdict="inconclusive")
    put(st, "dirty", dirty=True)
    put(st, "rounds", protocol="rounds")
    put(st, "backfill", source="backfill")
    put(st, "battery", env={**CLEAN, "power": "battery"})
    put(st, "throttled", env={**CLEAN, "thermal": "CPU_Speed_Limit = 80"})
    put(st, "unpinned", env={k: x for k, x in CLEAN.items() if k != "mlx_vlm"})
    d = publicdata.build(st.db)
    assert d["numbers"] == []
    for why in (
        "fewer than 10 pairs",
        "interval wider than 3.0%",
        "verdict inconclusive",
        "candidate tree dirty",
        "not the interleaved paired protocol",
        "not on AC power",
        "CPU throttled",
        "versions not pinned: mlx_vlm",
    ):
        assert why in d["excluded"], why
    assert any("not measured live" in k for k in d["excluded"])
