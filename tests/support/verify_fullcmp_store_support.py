"""Shared helpers of test_verify_fullcmp_store.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import json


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
