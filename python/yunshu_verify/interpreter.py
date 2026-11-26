"""Submit-time check that the interpreter yunshu-verify launches its GPU jobs with can import the engine's dependencies.

11-24: two owners lost a queue slot each (a refequiv job died after 3 s with ``No module named 'mlx_vlm'``, a kld job would have): they had run
``uv run`` inside a git worktree, whose own ``.venv`` is built without the engine extras, and the queued job's command line carried that
interpreter. The check is one CPU-only subprocess; it refuses before anything is submitted and names the interpreter and the fix.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

# locate the packages without importing them: the import took seconds of CPU and showed up as a "foreign model process" that held gpuq's
# quiet window of every timing job (an A/B driver runs this at each submit)
probe = "import importlib.util as u, sys; sys.exit(any(u.find_spec(m) is None for m in ('mlx_vlm', 'mlx_lm')))"
submitting = (
    "ab",
    "refequiv",
    "session",
    "run",
    "nightly",
    "cold-ab",
    "gate",
)  # the commands that put GPU jobs on the queue


def main_checkout_python(cwd: Path | None = None) -> str | None:
    """The main checkout's interpreter (a worktree shares its git directory with it), when that checkout has a virtual environment."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=cwd, capture_output=True, text=True, timeout=20,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    cand = Path(out).parent / ".venv" / "bin" / "python"
    return str(cand) if cand.exists() else None


def problem(python: str | None = None, run: Callable = subprocess.run) -> str | None:
    """None when ``python`` imports mlx_vlm and mlx_lm, else the refusal text (interpreter path, the import error, the fix)."""
    py = python or sys.executable
    try:
        res = run([py, "-c", probe], capture_output=True, text=True, timeout=120)
        ok, err = (
            res.returncode == 0,
            (res.stderr or "").strip().splitlines()[-1:] or [""],
        )
    except (OSError, subprocess.SubprocessError) as exc:
        ok, err = False, [str(exc)]
    if ok:
        return None
    fix = main_checkout_python()
    return (
        f"refusing to submit: the interpreter {py} cannot run `{probe}` ({err[0]}). Its jobs would die at start (a worktree's own .venv from "
        "`uv run` is built without the engine dependencies). Run yunshu-verify with an environment that has them"
        + (f", e.g. `{fix} -m yunshu_verify ...` (the main checkout's)" if fix else "")
        + "."
    )


check_enabled = True  # the unit-test conftest turns the check off for tests that run the CLI on a CPU-only box


def require(
    command: str, python: str | None = None, run: Callable = subprocess.run
) -> int:
    """0 when ``command`` does not submit or the interpreter is fine; else 2 after printing the refusal."""
    if not check_enabled or command not in submitting:
        return 0
    msg = problem(python, run)
    if msg:
        print(msg, file=sys.stderr)
        return 2
    return 0
