"""fixpath6 (11-28): a planner from a live checkout that moved wrote a decode_ctx cell into a speed spec; the run's older snapshot died with
ValueError hours later. Planner and harness come from one frozen tree, and the harness itself refuses a spec it cannot run at plan time."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import abstages_speed, cli_parser, harness, pairedspeed, queue  # noqa: E402


def spec_file(tmp_path: Path, kinds: list[str]) -> Path:
    p = tmp_path / "speed.pairs.spec.json"
    p.write_text(
        json.dumps(
            {"workloads": [{"kind": k, "size": 0, "max_pairs": 4} for k in kinds]}
        )
    )
    return p


def old_tree(tmp_path: Path) -> Path:
    """A harness snapshot older than the planner: its worker knows no ``--check`` and no decode_ctx."""
    t = tmp_path / "old"
    pkg = t / "python" / "yunshu_verify"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "__main__.py").write_text(
        "import sys\nsys.stderr.write('yunshu-verify: error: unrecognized arguments: --check\\n')\nsys.exit(2)\n"
    )
    return t


def test_an_old_harness_refuses_a_new_planners_spec_at_plan_time(tmp_path):
    why = abstages_speed.harness_refusal(
        old_tree(tmp_path), spec_file(tmp_path, ["decode", pairedspeed.DECODE_CTX_KIND])
    )
    assert why and "planner and harness differ" in why


def test_the_current_harness_accepts_its_own_cells_and_refuses_an_unknown_kind(
    tmp_path,
):
    ok = abstages_speed.harness_refusal(
        ROOT, spec_file(tmp_path, ["decode", pairedspeed.DECODE_CTX_KIND, "ttft_cold"])
    )
    assert ok is None
    why = abstages_speed.harness_refusal(
        ROOT, spec_file(tmp_path, ["decode", "decode_ctx_v9"])
    )
    assert why and "unknown workload kind 'decode_ctx_v9'" in why


def test_the_worker_refuses_an_unknown_kind_before_any_model_loads():
    with pytest.raises(ValueError, match="unknown workload kind"):
        pairedspeed.worker(
            {"workloads": [{"kind": "nope", "size": 0, "max_pairs": 1}]},
            lambda ev: None,
        )


def test_the_planner_re_executes_from_the_frozen_tree(tmp_path, monkeypatch):
    """Live checkout code != the snapshot: the process execs from the snapshot (env pin) instead of planning with live modules."""
    seen = {}
    monkeypatch.setattr(queue, "TREE", None)
    monkeypatch.setattr(queue, "snapshot_tree", lambda *a, **k: tmp_path)
    monkeypatch.setattr(
        os, "execve", lambda exe, argv, env: seen.update(argv=argv, env=env)
    )
    harness.enter_harness("ab", False, ["ab", "--label", "x"], skip_under_pytest=False)
    assert seen["argv"][1:4] == ["-m", "yunshu_verify", "ab"]
    assert seen["env"][harness.HARNESS_ENV] == str(tmp_path) and seen["env"][
        "PYTHONPATH"
    ].startswith(f"{tmp_path}/python")


def test_a_process_already_in_the_frozen_tree_does_not_re_exec_and_pins_queue_tree(
    monkeypatch,
):
    monkeypatch.setattr(queue, "TREE", None)
    monkeypatch.setenv(harness.HARNESS_ENV, str(ROOT))
    monkeypatch.setattr(
        os, "execve", lambda *a: pytest.fail("re-exec from the tree it already runs in")
    )
    harness.enter_harness("ab", False, ["ab"], skip_under_pytest=False)
    assert queue.TREE == ROOT
    monkeypatch.setattr(queue, "TREE", None)


def test_a_resume_reuses_the_runs_pinned_harness(tmp_path, monkeypatch):
    t = tmp_path / "pinned"
    t.mkdir()
    (tmp_path / "harness.json").write_text(json.dumps({"tree": str(t)}))
    monkeypatch.setattr(
        queue,
        "snapshot_tree",
        lambda *a, **k: pytest.fail("a resume must not take a newer snapshot"),
    )
    assert harness.pinned_harness(tmp_path) == t


def test_pin_modules_loads_every_verify_module_at_start():
    """No lazy import is left to pick up a moved live checkout hours into a run.

    Runs in a fresh interpreter: re-importing modules in this process would hand other test files' module
    references a second copy (order-dependent failures in test_verify_pairedspeed_long)."""
    import subprocess

    code = (
        "import sys\n"
        "from yunshu_verify import cli\n"
        "n = cli.pin_modules()\n"
        "need = {'yunshu_verify.pairedspeed', 'yunshu_verify.abstages_speed', 'yunshu_verify.probes'}\n"
        "assert n > 50, n\n"
        "assert need <= set(sys.modules), need - set(sys.modules)\n"
    )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [str(ROOT / "python"), os.environ.get("PYTHONPATH", "")]
        ),
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr[-2000:]


# one test per command that plans a run: it must enter the harness (re-exec from the frozen tree) before its handler runs
PLANNING = {
    "ab": (["--base", "a", "--cand", "b", "--model", "m", "--label", "l"], "cmd_ab"),
    "refequiv": (["--base", "a", "--cand", "b", "--model", "m"], "cmd_refequiv"),
    "contracts": ([], "cmd_contracts"),
    "blocks": ([], "cmd_blocks"),
    "hol-probe": ([], "cmd_hol_probe"),
    "run": ([], "cmd_run"),
    "gpu": (["--model", "m"], "cmd_gpu"),
    "cold-ab": (["--model", "m"], "cmd_cold_ab"),
}


@pytest.mark.parametrize("cmd", sorted(PLANNING))
def test_every_planning_command_enters_the_harness_before_its_handler_runs(
    cmd, monkeypatch
):
    from yunshu_verify import cli, interpreter

    args, handler = PLANNING[cmd]
    order: list[str] = []
    monkeypatch.setattr(
        harness,
        "enter_harness",
        lambda c, no_snap, argv, **k: order.append(f"enter:{c}"),
    )
    monkeypatch.setattr(cli, handler, lambda a: order.append("handler") or 0)
    monkeypatch.setattr(interpreter, "require", lambda c: 0)
    assert cli_parser.main([cmd, *args]) == 0
    assert order == [f"enter:{cmd}", "handler"]


def subcommands() -> set[str]:
    import contextlib
    import io
    import re

    err = io.StringIO()
    with contextlib.redirect_stderr(err), pytest.raises(SystemExit):
        cli_parser.main(["no-such-command"])
    return set(re.findall(r"'([a-z0-9-]+)'", err.getvalue().split("choose from", 1)[1]))


def test_the_exempt_list_only_names_real_commands_and_every_planning_command_is_outside_it():
    cmds = subcommands()
    assert cmds >= harness.NO_HARNESS, sorted(harness.NO_HARNESS - cmds)
    assert set(PLANNING) <= cmds and not set(PLANNING) & harness.NO_HARNESS
    # every other command is a harness command by default: a new subcommand cannot miss the rule
    assert {
        "nightly",
        "gate",
        "release",
        "probe",
        "train",
        "m3sweep",
    } <= cmds - harness.NO_HARNESS


def test_a_read_only_command_does_not_re_exec(monkeypatch):
    monkeypatch.setattr(queue, "TREE", None)
    monkeypatch.setattr(
        queue,
        "snapshot_tree",
        lambda *a, **k: pytest.fail("a read-only command takes no snapshot"),
    )
    harness.enter_harness("runs", False, ["runs"], skip_under_pytest=False)


def test_a_queued_tool_job_is_parsed_by_its_trees_own_parser_at_submit(tmp_path):
    argv = lambda tree, *rest: [
        "env",
        f"PYTHONPATH={tree}/python:{tree}",
        sys.executable,
        "-m",
        "yunshu_verify",
        *rest,
    ]  # noqa: E731
    # the current tree parses its own command
    assert harness.job_refusal(argv(ROOT, "coverage")) is None
    assert "cannot parse" in harness.job_refusal(
        argv(ROOT, "coverage", "--no-such-flag")
    )
    old = old_tree(tmp_path)  # a tree older than the planner has no --parse-only
    assert "planner and harness differ" in harness.job_refusal(
        argv(old, "speed-pairs-worker", "--spec", "s", "--events", "e")
    )
    # not a tool command
    assert (
        harness.job_refusal(
            ["env", "PYTHONPATH=/x/python", sys.executable, "script.py"]
        )
        is None
    )
    assert (
        harness.job_refusal(
            [
                "env",
                f"PYTHONPATH={ROOT}/python",
                sys.executable,
                "-m",
                "yunshu_verify.hol",
                "--out",
                "o",
            ]
        )
        is None
    )
