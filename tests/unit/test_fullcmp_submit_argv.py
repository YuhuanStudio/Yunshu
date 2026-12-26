"""The gpuq submit argv of every B1 job passes gpuq's own preflight (CPU only, no queue, no GPU).

Regression for the 2026-11-03 smoke: the job command was `/bin/sh -c "<main .venv python> fullcmp_quiet.py
gate ..."`, so gpuq preflight read the whole script as an input path and refused every submit. The job
now runs `/bin/sh <wrapper file>`; the body lives in the wrapper and every path it names is checked by
fullcmp_run.script_problems (gpuq preflight cannot see inside a job body).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fullcmp_pin_io import stub_pin_io  # noqa: E402

from tests.support.harness_path import use_harness
from yunshu_verify import paths as _vpaths
from yunshu_verify import paths as host


@pytest.fixture(autouse=True)
def _pin_io(monkeypatch):
    stub_pin_io(monkeypatch)


ROOT = Path(__file__).resolve().parents[2]
use_harness()
sys.path.insert(0, str(ROOT / "scripts" / "dev"))

import bench_engines as be  # noqa: E402
import fullcmp_run as fr  # noqa: E402
import gpuq_preflight  # noqa: E402

MAIN_CHECKOUT = host.MAIN_CHECKOUT

B1_ENGINES = sorted(e for e in be.MANIFEST_ENGINES if e not in be.UNSUPPORTED_ENGINES)


def _row(rid, engine, ctx=1024, kind="code", conc=1, group="27B"):
    return {
        "id": rid,
        "engine": engine,
        "model": group,
        "batch": "B1",
        "status": "unverified",
        "thinking": "off",
        "turns": "single",
        "media": "none",
        "sampling": "greedy",
        "prompt_kind": kind,
        "ctx": f"{ctx // 1024}K",
        "ctx_tokens": ctx,
        "out_len": 64,
        "conc": conc,
        "reps": 3,
        "est_gpu_min": 3.0,
        "table": "perf",
        "phases": ["conc"] if conc > 1 else ["decode"],
    }


@pytest.fixture
def fake_world(tmp_path, monkeypatch, fullcmp_head_pin):
    """Every input the job names exists under tmp_path, every output root is under tmp_path too.
    Real engine dirs do not exist on a dev checkout, so the model and the pinned tree are fakes."""
    model = tmp_path / "models" / "fake-27b"
    model.mkdir(parents=True)
    tree = tmp_path / "tree" / "python"
    tree.mkdir(parents=True)
    bin_yunshu = tmp_path / "venv" / "bin" / "yunshu"
    bin_yunshu.parent.mkdir(parents=True)
    bin_yunshu.write_text("#!/bin/sh\n")
    py = tmp_path / "venv" / "bin" / "python"
    py.write_text("#!/bin/sh\n")
    harness_py = tmp_path / "harness" / ".venv" / "bin" / "python"
    harness_py.parent.mkdir(parents=True)
    harness_py.write_text("#!/bin/sh\n")
    monkeypatch.setattr(fr, "MODEL_PATH", str(model))
    monkeypatch.setattr(fr, "HARNESS_PY", str(harness_py))
    monkeypatch.setattr(fr, "RAW_ROOT", tmp_path / "raw")
    monkeypatch.setattr(fr, "HOME_ROOT", tmp_path / "home")
    monkeypatch.setattr(fr, "WRAP_ROOT", tmp_path / "wrap")
    monkeypatch.setattr(fr, "QUIET_DIR", tmp_path / "quiet")
    monkeypatch.setattr(fr, "PREFLIGHT_DIR", tmp_path / "preflight")
    monkeypatch.setattr(fr, "AUDIT_DIR", tmp_path / "audit")
    monkeypatch.setattr(fr, "TFOUT_ROOT", tmp_path / "tfout")
    pin = {
        "version": "0.1.7.dev0",
        "sha": json.loads(fullcmp_head_pin.read_text())["sha"],
        "python_executable": str(py),
        "launch": {
            "harness_env": {
                "TFB_YUNSHU_BIN": str(bin_yunshu),
                "TFB_YUNSHU_SRC": str(tree),
                "PYTHONPATH": str(tree),
            }
        },
    }
    preview = json.loads(fullcmp_head_pin.read_text())
    preview["python_executable"] = str(py)
    preview["venv"] = str(tmp_path / "venv")
    preview["launch"]["harness_env"]["TFB_YUNSHU_BIN"] = str(bin_yunshu)
    monkeypatch.setattr(
        fr,
        "engine_pin",
        lambda engine, main_pin: preview if engine in fr.OWN_PIN_ENGINES else main_pin,
    )
    return {"pin": pin, "tmp": tmp_path}


def _b1_rows():
    rows = []
    for i, eng in enumerate(B1_ENGINES):
        rows.append(_row(f"c{i}a", eng))
        rows.append(_row(f"c{i}b", eng, conc=2))
    return rows


def _argv_problems(job, cwd):
    problems = list(gpuq_preflight.preflight(job.cmd, str(cwd), {}))
    return problems


def test_b1_covers_every_manifest_engine():
    # the test is only meaningful if it exercises every engine the batch can contain
    assert len(B1_ENGINES) >= 10, B1_ENGINES
    assert "yunshu" in B1_ENGINES  # manifest id; the tfbench id is yunshu-main


@pytest.mark.parametrize("profile_rep", [False, True])
def test_every_b1_submit_argv_passes_gpuq_preflight(fake_world, profile_rep):
    plan = fr.plan_batch(_b1_rows(), "B1", fake_world["pin"], profile_rep=profile_rep)
    assert plan.jobs, "B1 plan is empty"
    for job in plan.jobs:
        fr.write_wrapper(job)
        problems = _argv_problems(job, fr.REPO_ROOT)
        assert problems == [], f"{job.label}: {problems}"
        assert fr.script_problems(job.script) == [], job.label


def test_submit_argv_never_names_the_main_checkout(fake_world, monkeypatch, tmp_path):
    # production points every harness script at the frozen snapshot (fullcmp_run.use_harness) before
    # any job is written; the job paths must come from there, not from the live checkout this test runs in
    snap = tmp_path / "harness-snapshot" / "scripts" / "research"
    snap.mkdir(parents=True)
    for name in (
        "tfbench",
        "fullcmp_audit",
        "fullcmp_reps",
        "fullcmp_preflight",
        "fullcmp_quiet",
        "fullcmp_profile",
    ):
        (snap / f"{name}.py").write_text("")
    monkeypatch.setattr(fr, "SCRIPTS", snap)
    monkeypatch.setattr(fr, "TFBENCH", snap / "tfbench.py")
    monkeypatch.setattr(fr, "AUDIT", snap / "fullcmp_audit.py")
    monkeypatch.setattr(fr, "REPS", snap / "fullcmp_reps.py")
    monkeypatch.setattr(fr, "PREFLIGHT", snap / "fullcmp_preflight.py")
    monkeypatch.setattr(fr, "QUIET", snap / "fullcmp_quiet.py")
    monkeypatch.setattr(fr, "PROFILE_SCRIPT", snap / "fullcmp_profile.py")
    plan = fr.plan_batch(_b1_rows(), "B1", fake_world["pin"], profile_rep=True)
    for job in plan.jobs:
        argv = job.submit_argv()[1:]  # argv[0] is the literal gpuq path (user rule)
        for el in argv:
            assert "/Yunshu/.venv" not in el, (job.label, el)
            assert MAIN_CHECKOUT not in el, (job.label, el)
        assert job.cmd[0] == "/bin/sh"
        assert Path(job.cmd[1]).is_absolute()
        assert MAIN_CHECKOUT not in job.script, job.label
        assert "/Yunshu/.venv" not in job.script, job.label


def test_gate_is_a_step_inside_the_wrapper_not_the_argv(fake_world):
    plan = fr.plan_batch(_b1_rows(), "B1", fake_world["pin"])
    for job in plan.jobs:
        assert "fullcmp_quiet.py" not in " ".join(job.cmd)
        steps = [
            ln
            for ln in job.script.splitlines()[1:]
            if not ln.startswith(("cleanup_homes", "trap "))
        ]
        first = steps[0].split(" && ")[0]
        assert "fullcmp_quiet.py" in first and " gate " in first


def test_written_wrapper_is_an_executable_shell_script(fake_world):
    plan = fr.plan_batch(_b1_rows()[:2], "B1", fake_world["pin"])
    job = plan.jobs[0]
    path = fr.write_wrapper(job)
    text = path.read_text()
    assert text.startswith("#!/bin/sh\nset -e\n")
    assert text.rstrip().endswith(job.script.rstrip().splitlines()[-1])
    assert path.stat().st_mode & 0o111


def test_self_check_is_clean_for_every_b1_job(fake_world):
    plan = fr.plan_batch(_b1_rows(), "B1", fake_world["pin"], profile_rep=True)
    assert fr.self_check(plan.jobs) == {}


def test_self_check_refuses_a_missing_model(fake_world, monkeypatch):
    monkeypatch.setattr(fr, "MODEL_PATH", str(fake_world["tmp"] / "nope"))
    plan = fr.plan_batch(_b1_rows()[:2], "B1", fake_world["pin"])
    bad = fr.self_check(plan.jobs)
    assert bad, "a job with a missing model must not pass the self-check"
    # the wording differs by path root (model path vs input path); the claim is that the missing path is named
    missing = str(fake_world["tmp"] / "nope")
    assert any(missing in p for ps in bad.values() for p in ps), bad


def test_job_body_naming_the_main_checkout_is_refused(monkeypatch, tmp_path):
    # a driver running from a worktree: the main checkout is foreign, its paths are refused
    monkeypatch.setattr(fr, "REPO_ROOT", tmp_path / "wt-driver")
    assert fr.script_problems(f"set -e\n{_vpaths.MAIN_CHECKOUT}/.venv/bin/python x.py")


def test_driver_checkout_paths_are_not_main_checkout_references(monkeypatch, tmp_path):
    # the driver's own checkout is the harness it runs (e2e chains run from the main checkout): its
    # own paths are not references to a foreign main checkout; another main-checkout path still is
    own = tmp_path / "own"
    monkeypatch.setattr(fr, "REPO_ROOT", own)
    (own / "scripts").mkdir(parents=True)
    (own / "scripts" / "t.py").write_text("")
    (own / ".venv" / "bin").mkdir(parents=True)
    (own / ".venv" / "bin" / "python").write_text("")
    assert (
        fr.script_problems(f"set -e\n{own}/.venv/bin/python {own}/scripts/t.py") == []
    )
    refs = fr.script_problems(
        f"set -e\n{own}/.venv/bin/python {_vpaths.MAIN_CHECKOUT}/scripts/x.py"
    )
    assert any("main checkout" in p for p in refs)


def test_every_cell_carries_the_run_id_and_its_manifest_group(fake_world):
    # regression (2026-11-03 smoke3): tfbench failed closed on every job with "TFB_FULLCMP=1
    # requires TFB_RUN_ID, TFB_GROUP" because the runner never exported them
    plan = fr.plan_batch(_b1_rows(), "B1", fake_world["pin"], profile_rep=True)
    for job in plan.jobs:
        cells = [ln for ln in job.script.splitlines() if "tfbench.py" in ln]
        for ln in cells:
            assert f"TFB_RUN_ID={fr.RUN_ID}" in ln, job.label
            group = fr.comparison_group(job.cells[0])
            assert f"TFB_GROUP={group}" in ln, (job.label, group)


def test_driver_audit_manifest_has_a_pin_for_every_batch_engine(fake_world):
    # regression (2026-11-03 smoke3): the driver wrote pins for yunshu only, so every competitor
    # cell failed manifest_completeness with "engine tf-1.2.1 has no pin"
    rows = _b1_rows()
    plan = fr.plan_batch(rows, "B1", fake_world["pin"])
    man = fr.audit_manifest(rows, ["B1"], fake_world["pin"], plan.engine_order)
    for eng in plan.engine_order:
        assert eng in man["pins"], f"no pin for {eng}"
