"""How much memory the queue plans for a job: the newest real peaks of its workload, planned again at admission."""

import importlib
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts" / "dev"
NOW = 1_000_000.0


@pytest.fixture
def q(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path / "q"))
    sys.path.insert(0, str(DEV))
    import gpuq as module

    module = importlib.reload(module)
    module.paths.jobs.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(module.clock, "now", lambda: NOW)
    module.gpuq_policy._LEARNED.update(t=-1e18, peaks={}, floors={})
    # the M5: 137.4 GB and a 16 GB production reserve
    monkeypatch.setattr(
        module.gpuq_overrun,
        "budget_gb",
        lambda r: (137.4 - r) * module.gpuq_overrun.ADMIT_SHARE,
    )
    return module


def ran(q, n, peak, label="ci-local", **kw):
    q._write(
        q.paths.jobs / f"{label}-{n}.json",
        {
            "id": f"{label}-{n}",
            "label": label,
            "state": "done",
            "priority": 0,
            "submitted": NOW - 1000 * n - 100,
            "ended": NOW - 1000 * n,
            "peak_gb": peak,
            "cmd": ["true"],
            **kw,
        },
    )


def test_an_impossible_peak_does_not_hide_the_real_ones(q):
    for n, peak in ((3, 40.0), (2, 41.0), (1, 146.5)):
        ran(q, n, peak)
    assert q.gpuq_policy._need_gb({"label": "ci-local", "mem_gb": 16}) == 41.0


def test_an_impossible_overrun_stamp_is_no_floor(q):
    ran(q, 1, 41.0, overrun_gb=146.5)
    assert q.gpuq_policy._need_gb({"label": "ci-local", "mem_gb": 16}) == 41.0


def test_the_newest_runs_count_when_all_are_alike(q):
    ran(q, 50, 45.0)
    for n in range(1, q.gpuq_policy.LEARN_RUNS + 1):
        ran(q, n, 30.0 + n)
    assert q.gpuq_policy._need_gb({"label": "ci-local", "mem_gb": 16}) == 30.0 + 8


def test_small_runs_do_not_hide_the_big_one(q):
    """Review H66 Q-B: one run at 92 GB, then nine of another size at 18."""
    size = lambda n: ["py", "curve.py", "--ctx", str(n)]  # noqa: E731
    ran(q, 50, 92.0, label="s38-curve", cmd=size(160))
    for n in range(1, 10):
        ran(q, n, 18.0, label="s38-curve", cmd=size(40))
    plan = lambda n, gb: q.gpuq_policy._need_gb(  # noqa: E731
        {"label": "s38-curve", "mem_gb": gb, "cmd": size(n)}
    )
    assert plan(160, 20) == 92.0  # its own arguments
    assert plan(80, 20) == 92.0  # never run: the workload has more than one size
    assert plan(40, 15) == 18.0  # its own arguments again
    assert plan(40, 30) == 30  # never below what was declared


def test_the_same_arguments_with_far_apart_peaks_use_the_largest(q):
    ran(q, 50, 90.0)
    for n in range(1, 10):
        ran(q, n, 30.0)
    assert q.gpuq_policy._need_gb({"label": "ci-local", "mem_gb": 16}) == 90.0


def test_admission_plans_again_from_the_request(q):
    """The plan stored at submit was 109 GB (from an impossible peak); today's peaks say 41."""
    ran(q, 1, 41.0)
    stored = {"label": "ci-local", "mem_gb": 109.3, "mem_requested_gb": 16}
    gate = q.ServingGate()
    gate.cfg["reserve_gb"] = 16
    assert not q.gpuq_policy.mem_blocked(stored, gate, lambda: 60.0)
    assert q.gpuq_policy.mem_blocked(stored, gate, lambda: 50.0)
    # and the other way round: queued at its declaration, the workload has since been seen at 41 GB
    queued = {"label": "ci-local", "mem_gb": 16, "mem_requested_gb": 16}
    assert q.gpuq_policy.mem_blocked(queued, gate, lambda: 50.0)


def test_a_job_declared_at_zero_is_planned_at_its_learned_peak(q):
    ran(q, 1, 64.5, label="reach-fn")
    ran(q, 1, 1.5, label="lint")
    assert q.gpuq_policy._need_gb({"label": "reach-fn", "mem_gb": 0}) == 64.5
    assert q.gpuq_policy._need_gb({"label": "lint", "mem_gb": 0}) == 0


def test_serving_ok_without_memory_is_refused_when_the_command_names_a_model(
    q, tmp_path, monkeypatch
):
    import gpuq_remote

    model = tmp_path / "models" / "org" / "Big-27B"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    monkeypatch.setattr(gpuq_remote, "MODEL_ROOTS", (str(tmp_path / "models"),))
    monkeypatch.setattr(q, "_ensure_daemon", lambda: None)
    cmd = ["/usr/bin/true", "--model", str(model)]
    with pytest.raises(ValueError, match="names a checkpoint"):
        q.submit(cmd, "reach", 5, 0, serving_ok=True)
    assert q.submit(cmd, "reach", 5, 0, serving_ok=True, mem_gb=20)
    assert q.submit(["/usr/bin/true"], "lint", 5, 0, serving_ok=True)
