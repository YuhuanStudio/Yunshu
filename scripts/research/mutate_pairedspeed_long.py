"""Mutation check of the PM-SPEED-LONG-INFRA guards in pairedspeed.py: each mutant breaks one guard in a temp copy of the package and the
long-context test file must then fail. Exit 1 when a mutant survives (a guard without a test that depends on it)."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = "yunshu_verify/pairedspeed.py"
TESTS = ["tests/unit/test_verify_pairedspeed_long.py"]
# name -> (old, new): `old` must occur exactly once in pairedspeed.py
MUTANTS = {
    "heartbeat-never-emits": (
        '                emit(\n                    {\n                        "t": "hb",',
        '                (lambda *_: None)(\n                    {\n                        "t": "hb",',
    ),
    "deadline-never-hit": (
        "    return _Beat.deadline is not None and time.monotonic() >= _Beat.deadline - 1.0",
        "    return False",
    ),
    "timeout-not-capped": (
        "    if _Beat.deadline is None:\n        return timeout\n",
        "    return timeout\n",
    ),
    "timeout-fixed": (
        "    return TIMEOUT_BASE_S + max(0, tokens) * TIMEOUT_S_PER_TOKEN",
        "    return TIMEOUT_BASE_S",
    ),
    "budget-guard-ignores-last-round": (
        "while live and clock() - t0 - loading + last < budget_s:",
        "while live and clock() - t0 - loading < budget_s:",
    ),
    "partial-rows-keep-verdict": (
        '            "verdict": "inconclusive"\n            if r["verdict"] in ("ok", "improvement", "regression")\n            else r["verdict"],',
        '            "verdict": r["verdict"],',
    ),
    "long-floor-not-lowered": (
        "        return LONG_MIN_PAIRS if group == 1 else 2",
        "        return MIN_PAIRS if group == 1 else MIN_GROUPS",
    ),
    "plan-long-ignores-prefill": (
        "    per_block = sum(2 * 2 * s * PREFILL_S_PER_TOKEN for s in big)",
        "    per_block = 0",
    ),
}


def apply(src: str, name: str) -> str:
    old, new = MUTANTS[name]
    if src.count(old) != 1:
        raise SystemExit(
            f"mutant {name}: the target text occurs {src.count(old)} times (stale mutant table)"
        )
    return src.replace(old, new)


def run_mutant(name: str) -> bool:
    """True when the mutant is killed (the tests fail)."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        pkg = Path(td) / "python"
        shutil.copytree(
            ROOT / "python", pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
        f = pkg / TARGET
        f.write_text(apply(f.read_text(), name))
        env = {**os.environ, "PYTHONPATH": str(pkg), "PYTHONDONTWRITEBYTECODE": "1"}
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-x",
                "-p",
                "no:cacheprovider",
                *TESTS,
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        return r.returncode != 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    names = ap.parse_args(argv).names or list(MUTANTS)
    survived = []
    for n in names:
        killed = run_mutant(n)
        print(f"{n}: {'killed' if killed else 'SURVIVED'}", flush=True)
        if not killed:
            survived.append(n)
    return 1 if survived else 0


if __name__ == "__main__":
    raise SystemExit(main())
