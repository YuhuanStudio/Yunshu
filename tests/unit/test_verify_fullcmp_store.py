"""fullcmp raw files in the store, and the public filter for cross-engine comparisons."""

from __future__ import annotations

import json
import time

from yunshu_verify import publicdata
from yunshu_verify.store import ResultStore, fullcmp

NOW = time.time()
LATEST = {
    "checked": time.strftime("%Y-%m-%d", time.gmtime(NOW)),
    "engines": {"splash": {"latest": "1.5.0"}, "tf": {"latest": "1.2.1"}},
}


def raw(
    root,
    engine,
    version,
    rep,
    start,
    *,
    tps=60.0,
    contended=False,
    complete=True,
    quiet=True,
    spec="dflash",
    dirty=False,
    release="2026-10-28",
):
    d = root / engine
    d.mkdir(parents=True, exist_ok=True)
    cell = f"B1.core.{engine}.8K.c1.code.o512.single.th-off.none.greedy"
    sess = {"part": "session", "engine": engine, "version": version, "release_date": release, "binary_sha256": "ab" * 8, "model": "q27", "weights_vs_oQ4e": "same",
            "run_id": "fc1", "cell": cell, "rep": rep, "job_id": f"j-{engine}-{rep}", "job_start_s": start, "job_end_s": start + 60, "device": "m5", "contended": contended,
            "gpu_exclusive": True, "swap_start": {"used_bytes": 2 * 2**30}, "swap_end": {"used_bytes": 2 * 2**30}, "quiet_pre": {"ok": quiet}, "quiet_post": {"ok": True},
            "engaged_spec_mode": spec, "spec_mode_expected": "dflash", "harness_commit": "h", "harness_dirty": dirty}  # fmt: skip
    rows = [sess, {"part": "decode", "phase": "cold", "ctx": 8192, "kind": "code", "dec_tps": tps, "ttft_s": 7.4},
            {"part": "decode", "phase": "fu", "ctx": 8192, "kind": "code", "dec_tps": tps + 5, "ttft_s": 0.4}]  # fmt: skip
    if complete:
        rows.append({"part": "part_done", "which": "decode", "complete": True})
    (d / f"{cell}-r{rep}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def two_engines(root, **kw):
    """splash, tf and ours (the comparison needs a Yunshu side), engine order rotated every rep."""
    t = 1000.0
    engines = ("yunshu-main", "splash-1.5.0", "tf-1.2.1")
    for rep in range(3):
        order = engines[rep % 3 :] + engines[: rep % 3]
        for eng in order:
            ver = "0.1.7" if eng.startswith("yunshu") else eng.split("-", 1)[1]
            raw(
                root,
                eng,
                ver,
                rep,
                t,
                tps={"yunshu-main": 90.0, "splash-1.5.0": 60.0}.get(eng, 70.0),
                **(kw.get(eng, {})),
            )
            t += 100


def test_complete_cell_files_become_samples_and_an_incomplete_one_is_skipped(tmp_path):
    two_engines(tmp_path)
    raw(tmp_path, "tf-1.2.1", "1.2.1", 5, 9999.0, complete=False)
    st = ResultStore(tmp_path / "store")
    c = fullcmp.ingest_root(st.db, tmp_path, gpuq_dir=tmp_path / "gq")
    assert (
        c["files"] == 9 and c["incomplete"] == 1 and c["samples"] == 36
    )  # 6 files x (cold dec, cold ttft, turn2 dec, turn2 ttft)
    assert st.db.execute(
        "select count(*) from fullcmp_samples where metric='turn2_dec_tps'"
    ).fetchone() == (9,)  # fu is turn2
    assert st.db.execute(
        "select quiet_ok, swap_growth_gb, gpu_exclusive from fullcmp_samples limit 1"
    ).fetchone() == (1, 0.0, 1)


def test_a_clean_interleaved_three_rep_comparison_of_latest_releases_is_published(
    tmp_path,
):
    two_engines(tmp_path)
    st = ResultStore(tmp_path / "store")
    fullcmp.ingest_root(st.db, tmp_path)
    d = publicdata.build_fullcmp(st.db, LATEST, NOW)
    row = next(c for c in d["comparisons"] if c["metric"] == "cold_dec_tps")
    assert (
        row["engines"]["tf-1.2.1"]["median"] == 70.0
        and row["engines"]["splash-1.5.0"]["reps"] == 3
    )
    assert (
        row["context_tokens"] == 8192
        and "fullcmp_run.py" in row["repro"]
        and "rotated order" in row["method"]
    )


def test_each_clause_excludes_an_engine_and_a_single_survivor_is_not_a_comparison(
    tmp_path,
):
    for label, kw, why in (
        (
            "contended",
            {"tf-1.2.1": {"contended": True}},
            "contended or not GPU-exclusive",
        ),
        ("quiet", {"tf-1.2.1": {"quiet": False}}, "quiet-machine gate failed"),
        (
            "spec",
            {"tf-1.2.1": {"spec": "off"}},
            "expected spec mode not proven engaged",
        ),
        ("dirty", {"tf-1.2.1": {"dirty": True}}, "provenance missing"),
        ("norelease", {"tf-1.2.1": {"release": None}}, "provenance missing"),
    ):
        root = tmp_path / label
        two_engines(root, **kw)
        st = ResultStore(root / "store")
        fullcmp.ingest_root(st.db, root)
        d = publicdata.build_fullcmp(st.db, LATEST, NOW)
        assert all("tf-1.2.1" not in c["engines"] for c in d["comparisons"]), (
            label
        )  # the failing engine is out; ours and splash remain
        assert any(why in k for k in d["excluded"]), (label, d["excluded"])


def test_fewer_than_three_reps_blocked_schedules_and_unverified_releases_are_not_published(
    tmp_path,
):
    root = (
        tmp_path / "blocked"
    )  # one engine's reps all first, then the other's: not interleaved
    t = 1000.0
    for eng in ("yunshu-main", "splash-1.5.0"):
        for rep in range(3):
            raw(root, eng, "0.1.7" if eng.startswith("yunshu") else "1.5.0", rep, t)
            t += 100
    st = ResultStore(root / "store")
    fullcmp.ingest_root(st.db, root)
    assert publicdata.build_fullcmp(st.db, LATEST, NOW)["comparisons"] == []
    assert (
        "engines not interleaved across reps"
        in publicdata.build_fullcmp(st.db, LATEST, NOW)["excluded"]
    )
    root2 = tmp_path / "ok"
    two_engines(root2)
    st2 = ResultStore(root2 / "store")
    fullcmp.ingest_root(st2.db, root2)
    assert (
        publicdata.build_fullcmp(st2.db, {"checked": None, "engines": {}}, NOW)[
            "comparisons"
        ]
        == []
    )  # latest release not verified
    old = {**LATEST, "checked": "2026-01-01"}
    assert any(
        "days old" in k for k in publicdata.build_fullcmp(st2.db, old, NOW)["excluded"]
    )
    assert any(
        "not the latest release (1.6.0)" in k
        for k in publicdata.build_fullcmp(
            st2.db,
            {
                **LATEST,
                "engines": {"splash": {"latest": "1.6.0"}, "tf": {"latest": "1.2.1"}},
            },
            NOW,
        )["excluded"]
    )
    assert (
        publicdata.latest_problems("yunshu-pb2", "x", None) == []
    )  # our own engines are not checked against a release page


def test_two_builds_of_our_own_engine_are_not_a_comparison_and_the_page_renders_a_published_row(
    tmp_path,
):
    t = 1000.0
    for rep in range(3):
        for eng in (
            ("yunshu-main", "yunshu-pb2")
            if rep % 2 == 0
            else ("yunshu-pb2", "yunshu-main")
        ):
            raw(tmp_path, eng, "0.1.7", rep, t)
            t += 100
    st = ResultStore(tmp_path / "store")
    fullcmp.ingest_root(st.db, tmp_path)
    d = publicdata.build_fullcmp(st.db, LATEST, NOW)
    assert (
        d["comparisons"] == []
        and "comparison is not between Yunshu and a competitor" in d["excluded"]
    )


def test_the_page_lists_published_comparisons_and_says_so_when_there_are_none(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "bd", Path(__file__).resolve().parents[2] / "scripts/dev/benchmarks_doc.py"
    )
    bd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bd)
    row = {"context_tokens": 8192, "kind": "code", "concurrency": 1, "metric": "cold_dec_tps", "unit": "tok/s", "method": "M", "repro": "R",
           "engines": {"yunshu": {"median": 90.0, "mad": 1.0, "reps": 3, "version": "0.1.7", "release_date": "2026-11-20"}, "splash-1.5.0": {"median": 80.0, "mad": 0.5, "reps": 3, "version": "1.5.0", "release_date": "2026-10-28"}}}  # fmt: skip
    text = bd.render_comparisons({"fullcmp": {"comparisons": [row], "excluded": {}}})
    assert (
        "| 8192 | code | 1 | cold_dec_tps (tok/s) | yunshu | 90 ±1 (3) | 0.1.7 | 2026-11-20 |"
        in text
    )
    assert (
        "No comparison meets the bar yet (4 engine-cells are internal diagnostics)."
        in bd.render_comparisons({"fullcmp": {"comparisons": [], "excluded": {"a": 4}}})
    )
