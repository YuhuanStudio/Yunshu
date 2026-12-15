"""The orchestration of ``yunshu-verify quality`` (python/yunshu_verify/quality.py): engagement checks, calibration file, verdict assembly, fail-closed."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from kldcap import qmontecarlo as mc  # noqa: E402
from kldcap import qstats  # noqa: E402

from yunshu_verify import quality  # noqa: E402


def test_engagement_merges_servers_and_ignores_the_stamps_gpuq_adds(tmp_path):
    (tmp_path / "A").mkdir()
    (tmp_path / "C").mkdir()
    stamp = {"device": "m5", "execution_device": "m5", "remote_host": None}
    (tmp_path / "A" / "_engage.json").write_text(
        json.dumps({"rows_shared_steps": 300, "spec_windows": 90, **stamp})
    )
    (tmp_path / "C" / "_engage.json").write_text(
        json.dumps({"restored": {"w1": 832, "w2": 704, **stamp}, **stamp})
    )
    eng = quality.engagement(tmp_path)
    assert (
        eng["rows_shared_steps"] == 300
        and eng["restored"] == {"w1": 832, "w2": 704}
        and "device" not in eng
    )
    assert (
        quality.engaged("rows", eng) is None
        and quality.engaged("apc_prefill", eng) is None
    )
    assert quality.engaged("prefill", {}) is None


def test_apc_engagement_is_judged_on_the_arm_that_restored_not_the_zero_arms(tmp_path):
    for name, restored in (
        ("A", {"prose-0": 0, "prose-3": 0}),
        ("B", {"long-0": 0}),
        ("C", {"prose-0": 832, "code-0": 832}),
    ):
        (tmp_path / name).mkdir()
        (tmp_path / name / "_engage.json").write_text(
            json.dumps({"restored": restored})
        )
    eng = quality.engagement(tmp_path)
    assert quality.engaged("apc_decode", eng) is None
    (tmp_path / "C" / "_engage.json").write_text(
        json.dumps({"restored": {"prose-0": 832, "code-0": 0}})
    )
    assert "restored" in quality.engaged("apc_decode", quality.engagement(tmp_path))


def test_a_path_that_did_not_engage_is_named():
    assert "rows shared a decode batch" in quality.engaged(
        "rows", {"rows_shared_steps": 3}
    )
    assert "verify windows" in quality.engaged("spec", {"spec_windows": 0})
    assert "restored" in quality.engaged("apc_decode", {"restored": {"w": 0}})
    assert "restored" in quality.engaged("apc_prefill", {})


def test_the_family_maximum_ignores_identical_paths_and_nan():
    per = {
        "a": dict(identical=True, tmax=0.0),
        "b": dict(identical=False, tmax=2.5),
        "c": dict(identical=False, tmax=float("nan")),
    }
    assert quality.family_max(per) == 2.5 and quality.family_max({"a": per["a"]}) == 0.0


def test_the_arm_key_names_the_source_the_mode_and_the_settings():
    class Arm:
        key = "abc123"
        python = None

    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 10.0)
    a = quality.ArmSpec("n", Arm(), "base", {})
    assert a.key(ctx) == quality.ArmSpec("n", Arm(), "base", {}).key(ctx)
    assert a.key(ctx) != quality.ArmSpec("n", Arm(), "n-lanesk=4", {}).key(ctx)
    assert a.key(ctx) != quality.ArmSpec(
        "n", Arm(), "base", {"YUNSHU_PREFILL_MATMUL": "lane"}
    ).key(ctx)
    assert a.key(ctx) == quality.ArmSpec("other-name", Arm(), "base", {}).key(
        ctx
    )  # the name is a label, not part of the capture


def test_a_neutral_set_of_the_documented_kinds_and_controls_exist():
    names = {n[0] for n in quality.NEUTRAL}
    assert {"n-ragged64", "n-lanesk1", "n-prefill-stock"} <= names and len(names) >= 5
    assert {"scale0985", "tiesrev"} <= set(
        quality.OUTPUT_CONTROLS
    ) and quality.CONTROL_HOST in names


def test_calibrated_pipeline_on_synthetic_arms_gives_pass_for_neutral_and_fail_for_a_regression():
    rng = np.random.default_rng(11)
    raw = mc.make_base(rng, 16)
    base = qstats.ArmScores(
        raw["kld"], raw["reg"], raw["top1"], raw["block"], raw["stratum"]
    )
    arms = {"base": base} | {f"n{i}": mc.make_arm(rng, raw, 0.15) for i in range(5)}
    per = {
        (a, b): {"p": qstats.compare(arms[a], arms[b], mc.DOMAINS, boot=120)}
        for a in arms
        for b in arms
        if a != b
    }
    pairs = {k: quality.family_max(v) for k, v in per.items()}
    cal = qstats.calibrate(pairs, list(arms), "base")
    ok = {"p": qstats.compare(base, mc.make_arm(rng, raw, 0.15), mc.DOMAINS, boot=120)}
    bad = {
        "p": qstats.compare(
            base, mc.make_arm(rng, raw, 0.15, shift=0.1), mc.DOMAINS, boot=120
        )
    }
    assert (
        qstats.verdict_path(ok["p"], cal["c"]) == "PASS"
        and qstats.verdict_path(bad["p"], cal["c"]) == "FAIL"
    )


def test_a_capture_with_no_job_record_is_not_trusted_and_contention_is_only_counted(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(quality, "ROOT", tmp_path / "cache")
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    good, noisy, orphan = (
        tmp_path / "cache" / n / "A" for n in ("good", "noisy", "orphan")
    )
    for d in (good, noisy, orphan):
        d.mkdir(parents=True)
        (d / "_done.A.0of1.json").write_text("{}")
    for name, out, contended in (
        ("1-quality-a", good, False),
        ("2-quality-b", noisy, True),
    ):
        (jobs / f"{name}.json").write_text(
            json.dumps(
                {
                    "id": name,
                    "state": "done",
                    "cmd": ["python", "-m", "kldcap.qrun", "--out", str(out)],
                    "contended": contended,
                    "job_swap_mb": 12.0,
                    "contention_reasons": ["foreign process"],
                }
            )
        )
    gq = quality.Gpuq(jobs_dir=jobs)
    bad, stats = quality.capture_health(gq, [good.parent, noisy.parent, orphan.parent])
    assert (
        stats["jobs"] == 2
        and stats["contended"] == 1
        and stats["max_job_swap_mb"] == 12.0
    )
    # contention changes timing, not teacher-forced logits: counted, not voiding (captures run beside production)
    assert len(bad) == 1 and "no finished gpuq job record" in bad[0]
    assert quality.capture_health(gq, [good.parent])[0] == []


def _long_cells(tmp_path, cached=20000, tier="ram", shared=3, share_steps=400):
    for name in ("D", "E", "F"):
        (tmp_path / name).mkdir(exist_ok=True)
    cells = {
        "D": {"long-0": dict(kind="apclong", cached=cached, tier=tier)},
        "E": {"long-0": dict(kind="apcssd", cached=cached, tier="ssd")},
        "F": {
            w: dict(kind="apcshare", cached=cached, tier=tier)
            for w in ("long-0", "long-0@b")
        },
    }
    for name, c in cells.items():
        c = {
            **c,
            "device": "m5",
            "execution_device": "m5",
            "remote_host": None,
        }  # gpuq stamps the job's JSON
        (tmp_path / name / "_cells.json").write_text(json.dumps(c))
        (tmp_path / name / "_engage.json").write_text(
            json.dumps(
                {
                    "rows_shared_steps": share_steps,
                    "yunshu_counters": {"apc_shared_restore": shared},
                }
            )
        )
    return quality.engagement(tmp_path)


def test_long_apc_paths_need_a_restore_past_the_threshold_from_the_right_tier(tmp_path):
    eng = _long_cells(tmp_path)
    for p in quality.LONG_APC:
        assert quality.engaged(p, eng, need_shared=True) is None
    low = _long_cells(tmp_path, cached=1024)
    assert "below 4096" in quality.engaged("apc_long_decode", low)
    ssd = _long_cells(tmp_path)
    ssd["cells"]["apcssd:long-0"]["tier"] = (
        "ram"  # an SSD cell that hit the RAM tier scored nothing it names
    )
    assert "SSD-tier" in quality.engaged("apc_ssd_prefill", ssd)


def test_the_shared_cell_needs_rows_decoding_together_and_a_candidate_counts_shared_restores(
    tmp_path,
):
    solo = _long_cells(tmp_path, share_steps=3)
    assert "decoded together" in quality.engaged("apc_shared_decode", solo)
    none = _long_cells(tmp_path, shared=0)
    assert "shared restore never ran" in quality.engaged(
        "apc_long_prefill", none, need_shared=True
    )
    assert (
        quality.engaged("apc_long_prefill", none) is None
    )  # the base arm has no such counter
    assert "no apclong request" in quality.engaged("apc_long_decode", {})


def test_the_shared_counter_is_required_only_of_a_tree_that_has_the_setting(tmp_path):
    (tmp_path / "python" / "yunshu_engine").mkdir(parents=True)
    f = tmp_path / "python" / "yunshu_engine" / "settings.py"
    f.write_text('_add("YUNSHU_X", "bool", True, "")\n')
    assert not quality.tree_has_shared_prefix(tmp_path)
    f.write_text('_add("YUNSHU_SHARED_PREFIX", "bool", False, "")\n')
    assert not quality.tree_has_shared_prefix(tmp_path)
    f.write_text('_add("YUNSHU_SHARED_PREFIX", "bool", True, "")\n')
    assert quality.tree_has_shared_prefix(
        tmp_path
    ) and not quality.tree_has_shared_prefix(None)
