#!/usr/bin/env python3
"""Build (or check) the venv a fullcmp pin names, from the pinned tree's own lock: ``fullcmp_pin_venv.py build|check PIN.json``.

The pin records the worktree, the venv, the sha256 of ``uv.lock`` and the digest of the venv's python. ``build`` refuses when the worktree's HEAD or lock
differs from the pin, runs ``uv sync --frozen --no-dev`` (with the pin's extras) into the pin's venv, and then checks the python digest; ``check`` only
verifies. Every mismatch exits 1: a missing or different venv is an error, never a silent skip. Caches go to ``UV_CACHE_DIR`` (default: next to the venv)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(pin: dict) -> list[str]:
    problems = []
    py = Path(pin["python_executable"])
    if not py.exists():
        return [f"venv python missing: {py}"]
    if _sha(py) != pin.get("python_digest_sha256", _sha(py)):
        problems.append(f"python digest differs from the pin: {py}")
    if pin.get("packages"):
        probe = subprocess.run(
            [
                str(py),
                "-c",
                "import importlib.metadata as m,json,sys;print(json.dumps({n: m.version(n) for n in sys.argv[1:]}))",
                *pin.get("packages", {}),
            ],
            capture_output=True,
            text=True,
        )
        try:
            got = json.loads(probe.stdout)
        except ValueError:
            got = {}
            problems.append(
                f"cannot read the installed package versions: {probe.stderr.strip()[-200:]}"
            )
        for name, want in (pin.get("packages") or {}).items():
            if got and got.get(name) != want:
                problems.append(
                    f"package {name} is {got.get(name)} in the venv, the pin recorded {want} (rebuild: fullcmp_pin_venv.py build)"
                )
    wt = Path(pin["worktree"])
    if not wt.is_dir():
        problems.append(f"pinned worktree missing: {wt}")
    else:
        head = subprocess.run(
            ["git", "-C", str(wt), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        if head != pin["sha"]:
            problems.append(f"worktree HEAD {head[:12]} != pin {pin['sha'][:12]}")
        if _sha(wt / "uv.lock") != pin["uv_lock_sha256"]:
            problems.append("uv.lock differs from the pin")
    return problems


def build(pin: dict) -> list[str]:
    wt, venv = Path(pin["worktree"]), Path(pin["venv"])
    head = subprocess.run(
        ["git", "-C", str(wt), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    if head != pin["sha"] or _sha(wt / "uv.lock") != pin["uv_lock_sha256"]:
        return [f"worktree {wt} is not the pinned tree/lock; refusing to build"]
    env = {
        **os.environ,
        "UV_PROJECT_ENVIRONMENT": str(venv),
        "UV_LINK_MODE": "copy",
        "UV_CACHE_DIR": os.environ.get("UV_CACHE_DIR", str(venv.parent / "uv-cache")),
    }
    cmd = ["uv", "sync", "--frozen", "--no-dev"]
    for extra in pin.get("extras_synced", []):
        cmd += ["--extra", extra]
    r = subprocess.run(cmd, cwd=wt, env=env)
    if r.returncode != 0:
        return [f"uv sync failed rc={r.returncode}"]
    return check(pin)


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in ("build", "check"):
        print(__doc__)
        return 2
    pin = json.loads(Path(argv[1]).read_text())
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "scripts" / "research"))
    import fullcmp_checkout as checkout

    try:
        pin["sha"] = checkout.resolve_commit(repo, pin["sha"])
    except checkout.UnknownCommitError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="fullcmp-venv-") as output:
        with checkout.Checkouts(repo, Path(output)) as trees:
            pin["worktree"] = str(trees.checkout(pin["sha"]))
            problems = (build if argv[0] == "build" else check)(pin)
    for p in problems:
        print(f"fullcmp_pin_venv: {p}", file=sys.stderr)
    print("ok" if not problems else "FAILED")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
