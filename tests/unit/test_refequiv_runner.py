"""T0: the refactor equivalence judgment and the ABAB driver, with in-memory fake workers (no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

from yunshu_verify import paths as _vpaths

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from tests.support.refequiv_runner_support import LAYER, FakeWorker  # noqa: F401,F811
from yunshu_verify.refequiv import runner  # noqa: E402


def run(cand_kw, tmp_path, reps=12):
    made = []

    def spawn(tree, model, mode, ctx, log):
        kw = cand_kw if tree == "cand" else {}
        w = FakeWorker(tree, model, mode, ctx, log, seed=len(made), **kw)
        made.append(w)
        return w

    r = runner.measure(
        "base", "cand", "m", "mtp", reps=reps, outdir=tmp_path, spawn=spawn
    )
    assert all(w.quit_called for w in made)
    return r


def test_identical_trees_pass_and_need_no_speed_pairs(tmp_path):
    r = run({}, tmp_path)
    assert r["status"] == "PASS" and not r["speed_pairs"]
    assert all(t["equal"] for t in r["dispatch_trace"].values())


def test_extra_noop_kernel_per_layer_fails_and_names_the_first_dispatch(tmp_path):
    r = run({"extra": ["noop"]}, tmp_path)
    assert (
        r["status"] == "FAIL"
        and r["speed_pairs"]
        and "dispatch trace differs" in r["speed_pairs_reason"]
    )
    d = r["dispatch_trace"]["decode"]
    assert (
        not d["equal"]
        and d["only_cand"] == {"noop": 1}
        and d["first_index"] == len(LAYER) * 3
    )


def test_extra_python_call_per_layer_is_caught_by_the_counts(tmp_path):
    r = run({"calls": {"forward.py:layer": 3, "forward.py:extra": 3}}, tmp_path)
    assert (
        not r["call_counts"]["equal"]
        and "forward.py:extra" in r["call_counts"]["changed"]
    )
    assert (
        r["status"] == "PASS"
    )  # same dispatches and host time within noise: reported, no speed pair
    assert not r["speed_pairs"] and "call counts differ" in r["speed_pairs_reason"]


def test_clearly_slower_host_fails_and_asks_for_speed_pairs(tmp_path):
    r = run({"base_us": 1300.0}, tmp_path)
    assert (
        r["status"] == "FAIL"
        and r["host_us_per_round"]["verdict"] == "slower"
        and r["speed_pairs"]
    )


def test_a_worker_that_fails_to_start_stops_the_other(tmp_path):
    made = []

    def spawn(tree, model, mode, ctx, log):
        if tree == "cand":
            raise RuntimeError("worker exited rc=1")
        made.append(FakeWorker(tree, model, mode, ctx, log))
        return made[-1]

    try:
        runner.measure("base", "cand", "m", "mtp", outdir=tmp_path, spawn=spawn)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    assert made[0].quit_called


def test_too_few_reps_is_an_error_not_a_verdict(tmp_path):
    try:
        run({}, tmp_path, reps=4)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "at least 8" in str(e)


def test_cli_refequiv_submits_one_job_with_both_trees_and_reports(
    tmp_path, monkeypatch, capsys
):
    import argparse
    import json

    import pytest

    from tests.support.host_paths import unreadable_reason

    if (why := unreadable_reason(f"{_vpaths.BUILD_ROOT}")) is not None:
        pytest.skip(why)  # the tool snapshot tree is created on the benchmark volume

    from yunshu_verify import abrun, cli, session

    entry = {
        "id": "m",
        "devices": ["m5"],
        "dir": "x",
        "traits": ["dflash"],
        "mem_gb": 46,
    }
    (tmp_path / "models" / "x").mkdir(parents=True)
    monkeypatch.setattr(session, "catalog_entry", lambda m: entry)
    monkeypatch.setattr(session, "model_dirs", lambda e=None: [tmp_path / "models"])
    arms = {}

    def resolve(name, spec, pin=False, **kw):
        arms[name] = spec
        return type(
            "A", (), {"commit": spec * 8, "path": tmp_path / name, "python": None}
        )()

    monkeypatch.setattr(abrun, "resolve_arm", resolve)
    monkeypatch.setattr("yunshu_verify.target.preflight_tree", lambda *a, **k: None)
    monkeypatch.setattr(
        abrun, "check_mlx_pins", lambda *arms: None
    )  # the pin check has its own tests (test_verify_mlxpin)
    sub = {}
    res = {"status": "PASS", "mode": "mtp", "dispatch_trace": {}, "call_counts": {"equal": True, "changed": {}, "n_changed": 0},
           "host_us_per_round": {"base_median": 1, "cand_median": 1, "reps": 8, "threshold_us": 20, "verdict": "same",
                                 "diff": {"median": 0, "lo": -1, "hi": 1}}, "speed_pairs": False, "speed_pairs_reason": "ok"}  # fmt: skip

    records = [res, {**res, "mode": "dflash"}]

    class FakeQ:
        def submit(self, label, argv, **kw):
            sub.update(label=label, argv=argv, **kw)
            out = Path(argv[argv.index("--out") + 1])
            out.write_text(json.dumps(records))
            return "j1"

        def wait(self, jid, **kw):
            return type("J", (), {"state": "done", "rc": 0})()

        def log_tail(self, jid, n=12):
            return ""

    monkeypatch.setattr("yunshu_verify.cli_refequiv.Gpuq", FakeQ)
    ns = argparse.Namespace(
        base="a",
        cand="b",
        model="m",
        mode=None,
        reps=8,
        steps=16,
        priority=2,
        models_dir=None,
        results=str(tmp_path),
    )
    assert cli.cmd_refequiv(ns) == 0
    argv = sub["argv"]
    assert (
        arms == {"base": "a", "cand": "b"}
        and argv.count("--mode") == 2
        and "dflash" in argv
    )  # mtp + dflash by trait
    assert (
        str(tmp_path / "base") in argv
        and str(tmp_path / "cand") in argv
        and sub["quiet"] is True
    )
    assert "PASS" in capsys.readouterr().out
    res["status"] = "FAIL"
    assert cli.cmd_refequiv(ns) == 1
    res["status"] = "INCONCLUSIVE"
    assert cli.cmd_refequiv(ns) == 2
    records.pop()
    res["status"] = "PASS"
    assert cli.cmd_refequiv(ns) == 2  # missing requested dflash
    records.clear()
    assert cli.cmd_refequiv(ns) == 2


def test_worker_prompt_is_the_same_text_in_every_process_and_new_each_request():
    """A random tag per run made base and cand decode different text (first M5 pilot: 'different' traces that were two prompts)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "refequiv_worker_under_test", runner.WORKER
    )
    texts = []
    for _ in range(2):
        w = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(w)
        tok = type(
            "T",
            (),
            {
                "encode": staticmethod(lambda s: list(range(len(s)))),
                "decode": staticmethod(lambda ids: "x" * len(ids)),
            },
        )
        texts.append([w.prompt_of(tok, 64), w.prompt_of(tok, 64)])
    assert texts[0] == texts[1] and texts[0][0] != texts[0][1]


def test_worker_pins_the_depth_model_to_its_priors(monkeypatch):
    """CostCurve.observe and RoundDriver.chain_ms carry wall time into the draft depth; the worker must neutralise both."""
    import sys
    import types

    from yunshu_verify.refequiv import worker

    class CostCurve:
        def __init__(self):
            self.points = {}

        def observe(self, rows, ms, weight=0.2):
            self.points[rows] = ms

    class RoundDriver:
        def __init__(self):
            self.chain_ms = 0.0

    alloc = types.ModuleType("yunshu_engine.round_driver.allocate")
    alloc.CostCurve = CostCurve
    drv = types.ModuleType("yunshu_engine.round_driver.driver")
    drv.RoundDriver = RoundDriver
    pkg = types.ModuleType("yunshu_engine.round_driver")
    pkg.allocate = alloc
    for name, mod in (
        ("yunshu_engine", types.ModuleType("yunshu_engine")),
        ("yunshu_engine.round_driver", pkg),
        ("yunshu_engine.round_driver.allocate", alloc),
        ("yunshu_engine.round_driver.driver", drv),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    worker.pin_depth_model()
    c = CostCurve()
    c.observe(3, 99.0)
    d = RoundDriver()
    d.chain_ms = 7.0
    assert c.points == {} and d.chain_ms == 0.0


def test_a_shift_inside_the_floor_is_not_unclear(tmp_path):
    """A 10 us shift (floor 20 us) is noise; a few percent offset that the control base process does not share is a host change (11-26, was
    'same' under a 10 % floor with a 3107 us threshold)."""
    r = run({"base_us": 1010.0}, tmp_path)
    assert (
        r["status"] == "PASS"
        and r["host_us_per_round"]["verdict"] == "same"
        and not r["speed_pairs"]
    )


def test_describe_skips_the_gpuq_annotations_inside_dispatch_trace():
    """gpuq stamps device / execution_device into nested dicts: describe crashed with `string indices must be integers` after a good job."""
    from yunshu_verify.refequiv import runner

    res = {"mode": "mtp", "status": "PASS", "device": "m5",
           "dispatch_trace": {"decode": {"equal": True, "count_base": 3}, "device": "m5", "execution_device": "m5"},
           "call_counts": {"equal": True, "changed": {}, "n_changed": 0},
           "host_us_per_round": {"base_median": 1, "cand_median": 1, "reps": 12, "threshold_us": 2, "verdict": "same",
                                 "diff": {"median": 0, "lo": -1, "hi": 1}}, "speed_pairs": False, "speed_pairs_reason": "ok"}  # fmt: skip
    assert "decode dispatch trace: identical" in runner.describe(res)


def test_a_process_offset_of_the_same_tree_is_not_a_regression(tmp_path):
    """11-20 27B: base vs the same engine differed by +30 % in one job and -26 % in the next (a per-process offset): that was FAIL."""
    made = []

    def spawn(tree, model, mode, ctx, log):
        kw = (
            {"base_us": 1300.0} if (tree == "cand" or len(made) == 2) else {}
        )  # the cand and the base control process sit +30 %
        w = FakeWorker(tree, model, mode, ctx, log, seed=len(made), **kw)
        made.append(w)
        return w

    r = runner.measure("base", "cand", "m", "mtp", outdir=tmp_path, spawn=spawn)
    assert len(made) == 3 and all(w.quit_called for w in made)
    assert r["host_us_per_round"]["process_spread"] is not None
    assert r["status"] == "INCONCLUSIVE" and r["speed_pairs"], r[
        "host_us_per_round"
    ]  # a shift the size of the process spread is unclear, never FAIL


def test_changed_launch_shape_with_flat_prediction_skips_speed_pairs():
    """M25: same kernels, one dispatch's grid differs, the bound bytes do not: the trace differs but nothing is predicted to move."""
    base_trace = "k\t4,1,1\t32,1,1\tG\t1\t2\t0\n" * 3
    cand_trace = base_trace.replace("4,1,1", "8,1,1", 1)
    bytes_dump = "5000000\t0\t1\t0:5000000\n" * 3

    def mk(tr):
        return {
            "decode_trace": tr,
            "prefill_trace": tr,
            "decode_counts": {},
            "decode_bytes": bytes_dump,
            "prefill_bytes": bytes_dump,
        }

    run = {"host_us": [1000.0 + i for i in range(24)], "wall_us": [1.0] * 24}
    r = runner.compare(mk(base_trace), mk(cand_trace), [run] * 12, [run] * 12)
    assert (
        not r["dispatch_trace"]["decode"]["equal"] and r["cost"]["wall_pairs"] is False
    )
    assert r["speed_pairs"] is False and "cost model" in r["speed_pairs_reason"]


def test_a_few_percent_shift_the_base_control_does_not_share_is_slower(tmp_path):
    r = run({"base_us": 1060.0}, tmp_path)
    assert r["host_us_per_round"]["verdict"] == "slower" and r["speed_pairs"]


def test_default_modes_always_include_an_unpinned_arm():
    """b62827a40 switched Flash-Next's DEFAULT drafter DFlash -> MTP, and refequiv (mtp pinned on both trees) saw identical traces and skipped the
    TTFT cells. A model without the dflash trait now also gets the `default` mode, which pins nothing."""
    from yunshu_verify import cli_refequiv
    from yunshu_verify.refequiv import worker

    assert cli_refequiv.default_modes({"traits": []}) == ["mtp", "default"]
    assert cli_refequiv.default_modes({}) == ["mtp", "default"]
    assert cli_refequiv.default_modes({"traits": ["dflash"]}) == ["mtp", "dflash"]
    import inspect

    src = inspect.getsource(worker)
    # only mtp pins the drafter
    assert '"default"' in src and 'args.mode == "mtp"' in src


def test_a_small_ci_excluding_zero_is_slower_when_a_second_base_process_shows_the_spread_is_smaller():
    """Flash-Next 11-26: +478 us/round, CI [+133, +1157], threshold 3107 was 'same'. With a measured process spread below the shift it is slower."""
    tr = "k\t4,1,1\t32,1,1\tG\t1\t2\t0\n" * 3
    ready = {
        "decode_trace": tr,
        "prefill_trace": tr,
        "decode_counts": {},
        "decode_bytes": "",
        "prefill_bytes": "",
    }

    def runs(offset):
        return [
            {
                "host_us": [20000.0 + offset + (i % 3) * 20.0 + j for j in range(8)],
                "wall_us": [1.0] * 8,
            }
            for i in range(12)
        ]

    base, cand = runs(0.0), runs(478.0)
    proc = (runs(0.0), runs(5.0))
    r = runner.compare(ready, ready, base, cand, proc_runs=proc)
    assert (
        r["host_us_per_round"]["verdict"] == "slower"
        and r["status"] == "FAIL"
        and r["speed_pairs"]
    )


def test_completion_requires_every_requested_mode_and_documented_acceptance():
    cases = [
        ([], 2),
        ([{"mode": "mtp", "status": "PASS"}], 2),
        (
            [
                {"mode": "mtp", "status": "PASS"},
                {"mode": "default", "status": "INCONCLUSIVE"},
            ],
            2,
        ),
        ([{"mode": "mtp", "status": "PASS"}, {"mode": "default", "status": "PASS"}], 0),
        ([{"mode": "mtp", "status": "FAIL"}], 1),
        (
            [
                {"mode": "mtp", "status": "ACCEPTED"},
                {"mode": "default", "status": "PASS"},
            ],
            2,
        ),
        (
            [
                {
                    "mode": "mtp",
                    "status": "ACCEPTED",
                    "accepted_reason": "documented exception",
                },
                {"mode": "default", "status": "PASS"},
            ],
            0,
        ),
    ]
    for results, code in cases:
        assert runner.completion_code(results, ["mtp", "default"]) == code
