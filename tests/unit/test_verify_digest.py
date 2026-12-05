"""Auto-digest: findings from a landed run against the trend of its (model, metric), and an append-only unread queue."""

from __future__ import annotations

import json

from yunshu_verify import digest
from yunshu_verify.store import ResultStore, runs


def verdict(
    rid, started, cmed, *, overall="PASS", mverdict="ok", stages=None, noise=None
):
    pair = {"metric": "decode:prose", "n_pairs": 20, "verdict": mverdict, "delta_pct": -6.0 if mverdict == "regression" else 0.1,
            "ci_pct": [-1, 1], "mde_pct": 1.0, "tol_pct": 2.0, "base_median": cmed, "cand_median": cmed, "unit": "tok/s"}  # fmt: skip
    st = stages or [
        {
            "name": "speed",
            "status": "PASS",
            "reasons": [],
            "numbers": {"pairs": [pair], "resident": True},
        }
    ]
    return {"run_id": rid, "label": rid, "model": "m", "suite": "speed", "base": {"commit": "b"}, "cand": {"commit": "c"}, "overall": overall,
            "started": started, "ended": started + 1, "stages": st}  # fmt: skip


def seeded(tmp_path):
    st = ResultStore(tmp_path)
    for i in range(6):
        runs.ingest_ab(st.db, verdict(f"h{i}", float(i), 50.0 + 0.1 * (i % 2)))
    return st


def test_a_candidate_far_from_the_history_is_an_anomaly_and_a_regression_is_listed_first(
    tmp_path,
):
    st = seeded(tmp_path)
    runs.ingest_ab(
        st.db, verdict("new", 10.0, 38.0, overall="FAIL", mverdict="regression")
    )
    d = digest.build(st.db, "new")
    kinds = [f["kind"] for f in d["findings"]]
    assert kinds[0] == "regression" and "anomaly" in kinds and d["severity"] == 3


def test_a_clean_run_has_no_findings_and_a_short_history_gives_no_anomaly(tmp_path):
    st = seeded(tmp_path)
    runs.ingest_ab(st.db, verdict("ok", 10.0, 50.05))
    assert digest.build(st.db, "ok")["findings"] == []
    st2 = ResultStore(tmp_path / "fresh")
    runs.ingest_ab(st2.db, verdict("only", 1.0, 10.0))
    assert (
        digest.build(st2.db, "only")["findings"] == []
    )  # no history: nothing to compare with


def test_inconclusive_reasons_are_named_by_cause_and_noisy_rounds_are_unexplained_noise(
    tmp_path,
):
    st = ResultStore(tmp_path)
    stages = [{"name": "conc", "status": "INCONCLUSIVE", "reasons": ["solo_decode_tps: noise +-13.9% is above the 5.0% bound (rounds [1])"],
               "numbers": {"cells": [{"metric": "solo_decode_tps", "noise_pct": 13.9, "n": 4, "verdict": "neutral"}], "tol_pct": 5}}]  # fmt: skip
    runs.ingest_ab(
        st.db, verdict("r", 1.0, 50.0, overall="INCONCLUSIVE", stages=stages)
    )
    d = digest.build(st.db, "r")
    assert {f["kind"] for f in d["findings"]} == {"inconclusive", "noise"}
    assert any(
        "rounds-protocol noise above the bound" in f["what"] for f in d["findings"]
    )


def test_a_throttled_or_battery_host_is_an_env_finding_only_for_a_live_fingerprint(
    tmp_path,
):
    st = ResultStore(tmp_path)
    fp = {"power": "battery", "thermal": "CPU_Speed_Limit = 70", "load1": 9.0}
    runs.ingest_ab(st.db, verdict("live", 1.0, 50.0), env=fp)
    runs.ingest_ab(st.db, verdict("old", 2.0, 50.0), env=fp, env_source="backfill")
    assert {f["what"] for f in digest.build(st.db, "live")["findings"]} == {
        "the host was on battery",
        "the CPU was throttled to 70 %",
        "load average 9.0 while measuring",
    }
    assert digest.build(st.db, "old")["findings"] == []


def test_the_unread_queue_is_append_only_and_mark_read_removes_from_the_view(tmp_path):
    st = seeded(tmp_path)
    runs.ingest_ab(
        st.db, verdict("new", 10.0, 38.0, overall="FAIL", mverdict="regression")
    )
    path = digest.publish(tmp_path, digest.build(st.db, "new"))
    assert path.read_text().startswith("# new: FAIL")
    assert [e["id"] for e in digest.unread(tmp_path)] == ["new"]
    digest.mark_read(tmp_path, "new")
    assert digest.unread(tmp_path) == []
    assert len((tmp_path / "digests" / "UNREAD.jsonl").read_text().splitlines()) == 2
    json.loads((tmp_path / "digests" / "UNREAD.jsonl").read_text().splitlines()[0])


def _pair(delta, mde, verdict_="inconclusive"):
    return {"metric": "decode:prose", "n_pairs": 48, "verdict": verdict_, "delta_pct": delta, "ci_pct": [delta - mde, delta + mde], "mde_pct": mde,
            "tol_pct": 2.0, "base_median": 78.0, "cand_median": 76.0, "unit": "tok/s"}  # fmt: skip


def _noise_findings(tmp_path, pair):
    st = ResultStore(tmp_path)
    stage = [
        {
            "name": "speed",
            "status": "PASS",
            "reasons": [],
            "numbers": {"pairs": [pair], "resident": True},
        }
    ]
    runs.ingest_ab(st.db, verdict("r", 1.0, 76.0, stages=stage))
    return digest.build(st.db, "r")["findings"]


def test_a_narrow_interval_straddling_the_tolerance_is_a_real_effect_not_noise(
    tmp_path,
):
    """fv2-negctrl2-4pct-27b decode:prose: -2.67% with +-0.8% against a 2% tolerance was reported as 'interval wider than the tolerance allows'."""
    f = _noise_findings(tmp_path, _pair(-2.67, 0.8))
    assert [x["kind"] for x in f] == ["inconclusive"]
    assert (
        "real but near the tolerance 2.0%" in f[0]["what"]
        and "exceeds 2.8%" in f[0]["detail"]
    )


def test_a_wide_interval_is_noise_and_a_narrow_one_around_zero_is_not_called_wider_than_the_tolerance(
    tmp_path,
):
    wide = _noise_findings(tmp_path / "a", _pair(0.5, 3.0))
    assert (
        wide[0]["kind"] == "noise"
        and wide[0]["detail"] == "interval wider than the tolerance allows"
    )
    flat = _noise_findings(tmp_path / "b", _pair(0.2, 0.8))
    assert (
        flat[0]["kind"] == "noise"
        and "indistinguishable from zero" in flat[0]["detail"]
    )
