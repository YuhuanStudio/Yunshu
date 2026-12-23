#!/usr/bin/env python3
"""The kernel tests every full run skips (they need the M5 and a gpuq job), run as one job that fails when one of them does not run.

    python scripts/dev/gpu_kernel_tests.py --list
    scripts/dev/gpuq run --label kernel-tests --priority 0 --mem-gb 12 -- <venv>/bin/python scripts/dev/gpu_kernel_tests.py

The files are found by the marks that gate them, so a new gated test joins by being gated. A merge that touches a kernel quotes this
job's last line. A skip is a failure and is listed by test id; a skip that is right on this machine goes in ``ALLOWED``, with why.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATE = re.compile(
    r"mark\.m5_gpu\b|reason=\"needs an M5|skip\(\"needs M5|skip\(\"NAX (not available|prefill needs)|not is_nax_available\(\)|decline_reason\([^\n]*probe=False"
)
# test id -> why it may skip on the M5
ALLOWED: dict[str, str] = {}
# the gate's own tests talk about the mark without being gated by it
NOT_GATED = {"test_m5_gpu_gate.py", "test_tier_markers.py", "test_gpu_kernel_tests.py"}


def gated_files(root: Path = ROOT) -> list[str]:
    return [
        str(p.relative_to(root))
        for p in sorted((root / "tests/unit").rglob("test_*.py"))
        if p.name not in NOT_GATED and GATE.search(p.read_text(errors="replace"))
    ]


def read_junit(path: Path) -> tuple[int, list[tuple[str, str]], list[str]]:
    """(tests that ran, skipped as (id, reason), failed ids); a file skipped at import counts as one skipped id."""
    ran, skipped, failed = 0, [], []
    for case in ET.parse(path).getroot().iter("testcase"):
        ident = f"{case.get('classname')}::{case.get('name')}"
        skip = case.find("skipped")
        if skip is not None and skip.get("type") != "pytest.xfail":
            skipped.append((ident, skip.get("message", "")))
            continue
        ran += 1
        if case.find("failure") is not None or case.find("error") is not None:
            failed.append(ident)
    return ran, skipped, failed


def verdict(ran: int, skipped, failed, allowed=ALLOWED) -> tuple[bool, str]:
    unexpected = [(i, why) for i, why in skipped if i not in allowed]
    ok = bool(ran) and not failed and not unexpected
    lines = [f"SKIPPED {i}: {why}" for i, why in unexpected]
    lines += [f"FAILED {i}" for i in failed]
    lines.append(
        f"KERNEL TESTS {'PASS' if ok else 'FAIL'}: {ran} ran, {len(failed)} failed, {len(unexpected)} skipped"
    )
    return ok, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    files = gated_files()
    if a.list:
        print("\n".join(files))
        return 0
    if not os.environ.get("GPUQ_JOB_ID"):
        print("run through scripts/dev/gpuq: these tests use the GPU", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "junit.xml"
        env = dict(os.environ, HOME=tmp, PYTHONPATH=str(ROOT / "python"))
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
            + [f"--junitxml={report}", *files],
            cwd=ROOT,
            env=env,
        )
        if not report.exists():
            print("KERNEL TESTS FAIL: pytest wrote no report")
            return 1
        ok, text = verdict(*read_junit(report))
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
