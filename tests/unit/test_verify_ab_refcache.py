"""The reference cache in `ab`: the base arm's deterministic captures are stored once per (checkpoint, base commit, device, cells, settings); the next A/B loads the candidate only."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "python"))

from tests.support import verify_ab_support as tv  # noqa: E402,F401  (the fixture)
from tests.support.verify_ab_support import repo  # noqa: E402,F401  (the fixture)
from yunshu_verify import refcache  # noqa: E402


def arms_of(gq, i):
    return [a["name"] for a in gq.submits[i]["spec"]["arms"]]


def run(tmp_path, repo, monkeypatch, label, **kw):  # noqa: F811
    monkeypatch.setattr(refcache, "device_class", lambda: "m5")
    return tv.run_ab(
        tmp_path / label,
        repo,
        monkeypatch,
        {**tv.BASE_SCRIPT},
        suite="identity",
        label=label,
        no_ref_cache=False,
        refcache_dir=str(tmp_path / "ref"),
        **kw,
    )


def test_the_second_ab_on_the_same_base_runs_no_base_arm_and_reaches_the_same_verdict(
    tmp_path,
    repo,  # noqa: F811
    monkeypatch,  # noqa: F811
):
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    code1, v1, gq1, _ = run(tmp_path, repo, monkeypatch, "first")
    assert "base" in arms_of(gq1, 0) and any((tmp_path / "ref").rglob("record.json")), (
        "the first run runs the base and stores it"
    )
    code2, v2, gq2, _ = run(tmp_path, repo, monkeypatch, "second")
    assert "base" not in arms_of(gq2, 0) and "cand" in arms_of(gq2, 0), (
        "the second run loads the candidate only"
    )
    assert (code1, v1["overall"]) == (code2, v2["overall"]) == (0, "PASS")
    assert tv.stage(v1, "identity")["numbers"] == tv.stage(v2, "identity")["numbers"], (
        "the comparison against the cached base equals the comparison against a fresh one"
    )


def test_a_cached_reference_never_hides_a_candidate_difference(
    tmp_path,
    repo,  # noqa: F811
    monkeypatch,  # noqa: F811
):
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    run(tmp_path, repo, monkeypatch, "first")
    monkeypatch.setattr(refcache, "device_class", lambda: "m5")
    script = {"capture": tv.digest_capture(drift=True)}
    code, v, gq, _ = tv.run_ab(
        tmp_path / "second",
        repo,
        monkeypatch,
        script,
        suite="identity",
        label="second",
        no_ref_cache=False,
        refcache_dir=str(tmp_path / "ref"),
    )
    assert "base" not in arms_of(gq, 0) and code == 1 and v["overall"] == "FAIL"


def test_another_device_class_or_a_disabled_cache_runs_the_base(
    tmp_path,
    repo,  # noqa: F811
    monkeypatch,  # noqa: F811
):
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    (tmp_path / "third").mkdir()
    run(tmp_path, repo, monkeypatch, "first")
    monkeypatch.setattr(refcache, "device_class", lambda: "m3")
    _, _, gq, _ = tv.run_ab(
        tmp_path / "second",
        repo,
        monkeypatch,
        {**tv.BASE_SCRIPT},
        suite="identity",
        label="second",
        no_ref_cache=False,
        refcache_dir=str(tmp_path / "ref"),
    )
    assert "base" in arms_of(gq, 0), (
        "M3 and M5 arithmetic differ: another device class is another reference"
    )
    monkeypatch.setattr(refcache, "device_class", lambda: "m5")
    _, _, gq, _ = tv.run_ab(
        tmp_path / "third",
        repo,
        monkeypatch,
        {**tv.BASE_SCRIPT},
        suite="identity",
        label="third",
        no_ref_cache=True,
        refcache_dir=str(tmp_path / "ref"),
    )
    assert "base" in arms_of(gq, 0), "--no-ref-cache always runs the base"
