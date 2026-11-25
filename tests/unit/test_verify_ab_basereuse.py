"""Base-arm reuse and GPU chunking of `ab` (VERIFY2 b57): a measured base cell is not run again; a long run is a chain of bounded chunks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "python"))

from tests.support import shared_verify_ab as tv  # noqa: E402
from tests.support.shared_verify_ab import repo  # noqa: E402,F401  (the fixture)
from yunshu_verify import abrun, basereuse, refcache  # noqa: E402


def arms_of(gq, i):
    return [a["name"] for a in gq.submits[i]["spec"]["arms"]]


def run(tmp_path, repo, monkeypatch, label, suite="identity", script=None, **kw):  # noqa: F811
    monkeypatch.setattr(refcache, "device_class", lambda: "m5")
    (tmp_path / label).mkdir(exist_ok=True)
    logs: list[str] = []
    monkeypatch.setattr(abrun.Runner, "canary", lambda self, tag: {"matmul_ms": 2.5, "copy_gbps": 480.0})
    out = tv.run_ab(
        tmp_path / label,
        repo,
        monkeypatch,
        script or {**tv.BASE_SCRIPT},
        **{"suite": suite, "label": label, "no_base_reuse": False, "base_reuse_dir": str(tmp_path / "base"), **kw},
    )
    return (*out, logs)


def test_a_deterministic_base_is_reused_by_the_next_run(tmp_path, repo, monkeypatch):  # noqa: F811
    c1, v1, gq1, _, _ = run(tmp_path, repo, monkeypatch, "first")
    assert "base" in arms_of(gq1, 0) and any((tmp_path / "base").rglob("record.json"))
    assert v1["base_reused"] == []
    c2, v2, gq2, _, _ = run(tmp_path, repo, monkeypatch, "second")
    assert "base" not in arms_of(gq2, 0) and "cand" in arms_of(gq2, 0)
    assert (c1, v1["overall"]) == (c2, v2["overall"]) == (0, "PASS")
    assert v2["base_reused"] and v2["base_reused"][0]["label"] == "first"
    assert tv.stage(v1, "identity")["numbers"] == tv.stage(v2, "identity")["numbers"]


def test_a_reused_base_never_hides_a_candidate_difference(tmp_path, repo, monkeypatch):  # noqa: F811
    run(tmp_path, repo, monkeypatch, "first")
    code, v, gq, _, _ = run(tmp_path, repo, monkeypatch, "second", script={"capture": tv.digest_capture(drift=True)})
    assert "base" not in arms_of(gq, 0) and code == 1 and v["overall"] == "FAIL"


def test_disabled_or_other_device_or_other_settings_runs_the_base(tmp_path, repo, monkeypatch):  # noqa: F811
    run(tmp_path, repo, monkeypatch, "first")
    _, _, gq, _, _ = run(tmp_path, repo, monkeypatch, "off", no_base_reuse=True)
    assert "base" in arms_of(gq, 0)
    _, _, gq, _, _ = run(tmp_path, repo, monkeypatch, "env", env=["YUNSHU_KV_BITS=8"])
    assert "base" in arms_of(gq, 0), "another base setting is another fingerprint"
    monkeypatch.setattr(refcache, "device_class", lambda: "m3")
    (tmp_path / "dev").mkdir()
    _, _, gq, _ = tv.run_ab(
        tmp_path / "dev", repo, monkeypatch, {**tv.BASE_SCRIPT}, suite="identity", label="dev",
        no_base_reuse=False, base_reuse_dir=str(tmp_path / "base"),
    )
    assert "base" in arms_of(gq, 0)


def test_timing_base_is_reused_inside_its_window_and_not_after(tmp_path, repo, monkeypatch):  # noqa: F811
    sc = {**tv.BASE_SCRIPT, "metrics": tv.metrics(80, 80.5, (0.01, -0.01, 0.0))}
    c1, v1, gq1, _, _ = run(tmp_path, repo, monkeypatch, "first", suite="speed_long", script=sc)
    assert c1 == 0 and len(gq1.submits) == 3
    c2, v2, gq2, _, _ = run(tmp_path, repo, monkeypatch, "second", suite="speed_long", script=sc)
    assert c2 == 0 and v2["overall"] == v1["overall"]
    assert all("base" not in arms_of(gq2, i) for i in range(len(gq2.submits))), "the base's timing rounds come from the store"
    assert len(v2["base_reused"]) >= 3
    # past the window the base is measured again
    for f in (tmp_path / "base").rglob("record.json"):
        d = json.loads(f.read_text())
        d["created"] -= 48 * 3600
        f.write_text(json.dumps(d))
    _, _, gq3, _, _ = run(tmp_path, repo, monkeypatch, "third", suite="speed_long", script=sc)
    assert any("base" in arms_of(gq3, i) for i in range(len(gq3.submits)))


def test_a_contended_timing_job_is_not_stored(tmp_path, repo, monkeypatch):  # noqa: F811
    sc = {**tv.BASE_SCRIPT, "metrics": tv.metrics(80, 80.5, (0.0, 0.0, 0.0))}
    run(tmp_path, repo, monkeypatch, "first", suite="speed_long", script=sc, gq_kw={"contended": (0, 1, 2, 3, 4, 5, 6, 7, 8)})
    recs = [json.loads(f.read_text()) for f in (tmp_path / "base").rglob("record.json")]
    assert not [r for r in recs if r["cell"] == "ab_speed_decode_long"], "a contended measurement is no reference"


def raw_runner(tmp_path, repo, monkeypatch, gq, **kw):  # noqa: F811
    """A Runner on a shared results dir that can be run again (tv.run_ab reads a verdict, which a chunk pause does not write)."""
    from yunshu_verify import manifest

    monkeypatch.setattr(manifest, "build", lambda: tv._MANIFEST[0] if tv._MANIFEST else tv._MANIFEST.append(manifest.build()) or tv._MANIFEST[0])
    monkeypatch.setattr(abrun.cov, "evaluate_repo", tv._repo_coverage_once)
    monkeypatch.setattr(abrun, "resolve_model_dir", lambda entry, dirs: tmp_path)
    monkeypatch.setattr(abrun.queue, "resolve_model_dir", lambda entry, dirs: tmp_path)
    monkeypatch.setattr(abrun.Runner, "canary", lambda self, tag: {"matmul_ms": 2.5, "copy_gbps": 480.0})
    a = tv.args(tmp_path, repo, base=str(repo), suite="speed_long", label="chunk", **kw)
    return abrun.Runner(a, gq=gq, log=lambda m: None, results=Path(a.results))


def test_chunk_cap_stops_between_jobs_and_the_same_command_resumes(tmp_path, repo, monkeypatch):  # noqa: F811
    sc = {**tv.BASE_SCRIPT, "metrics": tv.metrics(80, 80.5, (0.01, -0.01, 0.0))}
    gq = tv.FakeGq(sc)  # each fake job is 60 s of GPU, so a 1.5 min chunk runs two jobs
    chunks = []
    for _ in range(4):
        rn = raw_runner(tmp_path, repo, monkeypatch, gq, chunk_min=1.5, no_base_reuse=True)
        code = rn.run()
        chunks.append(code)
        if code != abrun.ChunkPause.exit_code:
            break
    assert chunks[0] == abrun.ChunkPause.exit_code and chunks[-1] == 0, chunks
    assert not (rn.dir / "verdict.json").exists() or json.loads((rn.dir / "verdict.json").read_text())["overall"] == "PASS"
    assert len(gq.submits) == 3, "no job ran twice across the chunks"
    st = json.loads((rn.dir / "state.json").read_text())
    assert st["status"] == "finished"


def test_chunk_state_is_visible_in_status(tmp_path, repo, monkeypatch, capsys):  # noqa: F811
    from yunshu_verify import cli_ab

    sc = {**tv.BASE_SCRIPT, "metrics": tv.metrics()}
    rn = raw_runner(tmp_path, repo, monkeypatch, tv.FakeGq(sc), chunk_min=0.5, no_base_reuse=True)
    assert rn.run() == abrun.ChunkPause.exit_code
    cli_ab.cmd_ab_status(type("A", (), {"run": str(rn.dir)})())
    assert "CHUNK PAUSED" in capsys.readouterr().out


def test_basereuse_key_helpers():
    assert basereuse.valid({"cell": "c", "events": [1], "created": 100.0}, "c", True, 100.0 + 3600, 7200)
    assert not basereuse.valid({"cell": "c", "events": [1], "created": 100.0}, "c", True, 100.0 + 9000, 7200)
    assert basereuse.valid({"cell": "c", "events": [1], "created": 0.0}, "c", False, 1e9, 7200)
    assert not basereuse.valid({"cell": "d", "events": [1], "created": 0.0}, "c", False, 1.0, 7200)
    assert not basereuse.storable([{"t": "cell", "cell_id": "c", "status": "FAIL"}], "c")
    assert not basereuse.storable([], "c")


def _fake_results(root: Path, n: int, gpu_s: float, **rec_kw) -> None:
    from yunshu_verify import jobest

    for i in range(n):
        d = root / "ab" / f"hist{i}"
        d.mkdir(parents=True)
        (d / "a0.a1.spec.json").write_text(json.dumps({"model": "m", "arms": [{"cells": ["x"]}, {"cells": ["x"]}]}))
        (d / "state.json").write_text(json.dumps({"jobs": {"a0.a1": {"final": True, "complete": True, "timing": True, "gpu_s": gpu_s, **rec_kw}}}))
    assert jobest.signature([["x"], ["x"]])


def test_timing_job_timeout_comes_from_measured_history(tmp_path):
    from yunshu_verify import jobest

    _fake_results(tmp_path, 4, 1200.0)
    hist = jobest.job_history(tmp_path, "m", timing=True)
    got = jobest.whole_job_timeout_min([["x"], ["x"]], hist, 240.0)
    assert got and got[0] == pytest.approx(26.0) and "whole-job p95" in got[1]  # 1200 s x 1.3
    assert jobest.job_history(tmp_path, "m") == {}, "the non-timing history does not mix with it"
    assert jobest.whole_job_timeout_min([["y"], ["x"]], hist, 240.0) is None


def test_contended_timing_runs_do_not_inflate_the_declared_timeout(tmp_path):
    from yunshu_verify import jobest

    _fake_results(tmp_path, 4, 9000.0, contended=True)
    assert jobest.job_history(tmp_path, "m", timing=True) == {}


def test_runner_declares_the_measured_timeout_for_timing_jobs(tmp_path, repo, monkeypatch):  # noqa: F811
    gq = tv.FakeGq({**tv.BASE_SCRIPT, "metrics": tv.metrics()})
    rn = raw_runner(tmp_path, repo, monkeypatch, gq, no_base_reuse=True)
    rn.setup()
    _fake_results(tmp_path / "res", 4, 600.0)
    arms = [{"name": "base", "cells": ["x"]}, {"name": "cand", "cells": ["x"]}]
    rn.entry["id"] = "m"
    t, why = rn.job_timeout_min(arms, True, 240.0)
    assert t == pytest.approx(13.0) and "timing job, whole-job p95" in why
    assert rn.job_timeout_min([{"name": "base", "cells": ["nope"]}], True, 240.0) == (240.0, "timing job: fixed estimate")
