"""Planner and harness are one frozen tree (fixpath6, 11-28): the code that plans a run must be the code its queued jobs run.

A detached child or a resume that imported lazily from a live checkout that had moved wrote a ``decode_ctx`` cell into a spec its older snapshot could
not run; the job died hours later. Two shared rules, applied to every subcommand by ``cli_parser.main`` and to every queued tool job by
``Gpuq.submit`` so a new command cannot miss them:

* ``enter_harness``: the process re-executes itself from the run's frozen tree (the tree pinned by ``YV_HARNESS_TREE`` / ``<run>/harness.json``,
  else a fresh snapshot of HEAD) and sets ``queue.TREE``. Commands that only read stores or run inside a job already (``NO_HARNESS``) are exempt.
* ``job_refusal``: a queued job that runs ``yunshu-verify <sub> ...`` from a tree is parsed by that tree's own parser (``--parse-only``) at submit
  time: a command or flag the tree does not know (an older tree, a newer planner) is an INFRA error now, not an argparse failure in the job.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from . import queue

HARNESS_ENV = "YV_HARNESS_TREE"  # the frozen tree a run's planner AND its jobs run from

# Subcommands that do not plan a run from this checkout: read-only views, and the workers that already run inside a job's tree. Everything else
# (every command that can queue a job, now or after the next change) re-executes from a snapshot.
NO_HARNESS = frozenset(
    {
        "coverage", "optmatrix", "tiers", "manifest", "refactor-parity", "migrate-status", "runs", "costs", "impact", "reindex", "recalibrate-est",
        "ab-status", "ab-wait", "ab-orphans", "ab-reprioritize", "compare", "preflight",
        "session", "ab-worker", "speed-pairs-worker", "cold-ab-worker",
    }
)  # fmt: skip


def code_tree() -> Path:
    """The checkout whose modules this process runs."""
    return Path(__file__).resolve().parents[2]


def pinned_harness(rd: Path) -> Path:
    """The tree a run is pinned to: the one its first process recorded (a chunk resume reuses it), else a fresh snapshot of HEAD."""
    pin = rd / "harness.json"
    try:
        t = Path(json.loads(pin.read_text())["tree"])
        if t.is_dir():
            return t
    except (OSError, ValueError, KeyError):
        pass
    t = queue.TREE or queue.snapshot_tree()
    pin.write_text(json.dumps({"tree": str(t)}))
    return t


def enter_harness(
    cmd: str, no_snapshot: bool, argv: list[str], *, skip_under_pytest: bool = True
) -> None:
    """Planner == harness: re-exec from the frozen tree (see the module doc). ``skip_under_pytest``: a unit test calling ``main`` must not replace
    the test process (the tests of this function pass False and patch ``os.execve``)."""
    if cmd in NO_HARNESS or queue.TREE is not None or no_snapshot:
        return
    if skip_under_pytest and "pytest" in sys.modules:
        return
    pinned = os.environ.get(HARNESS_ENV)
    try:
        tree = Path(pinned) if pinned else queue.snapshot_tree()
    # not a git checkout (an installed copy): plan where we are
    except (subprocess.CalledProcessError, OSError):
        return
    if code_tree() != tree.resolve():
        env = dict(os.environ, **{HARNESS_ENV: str(tree)})
        env["PYTHONPATH"] = f"{tree / 'python'}:{tree}"
        os.execve(sys.executable, [sys.executable, "-m", "yunshu_verify", *argv], env)
    queue.TREE = tree


def check_argv(tree: Path, argv: list[str]) -> str | None:
    """The reason the tree's own parser cannot take ``yunshu-verify <argv>``; None when it can. A tree without ``--parse-only`` (older than the
    planner) answers with an argparse error, which is the refusal we want."""
    r = subprocess.run(
        [sys.executable, "-m", "yunshu_verify", "--parse-only", *argv],
        env=dict(os.environ, PYTHONPATH=f"{tree / 'python'}:{tree}"),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if r.returncode == 0:
        return None
    tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or ["no output"]
    return f"the harness tree {tree} cannot parse `yunshu-verify {' '.join(argv[:3])} ...` (planner and harness differ): {tail[0][:200]}"


def job_refusal(argv: list[str]) -> str | None:
    """For a queued ``env PYTHONPATH=<tree>/python ... -m yunshu_verify <sub> ...`` job: the refusal reason from ``check_argv``, else None. Any
    other job (a script, a pytest run, ``-m yunshu_verify.hol``) is not a tool command and is not checked."""
    tree = None
    for a in argv[:6]:
        if a.startswith("PYTHONPATH="):
            first = a.split("=", 1)[1].split(":")[0]
            tree = Path(first).parent if first.endswith("/python") else None
    try:
        i = argv.index("-m")
    except ValueError:
        return None
    if (
        tree is None
        or argv[i + 1 : i + 2] != ["yunshu_verify"]
        or len(argv) <= i + 2
        or not (tree / "python" / "yunshu_verify").is_dir()
    ):
        return None
    return check_argv(tree, argv[i + 2 :])
