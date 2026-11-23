#!/usr/bin/env python3
"""ci-local's refusal to run its unit suite on the M5 beside a running gpuq job (M27-7).

``YUNSHU_CI_OUTSIDE_GPUQ=1`` lets ci-local run outside gpuq on a machine with no timing work; this guard makes that true: it exits 2
(refuse) while ``gpuq status`` lists a job running on the M5. 2026-11-20: an override run of ``pytest tests/unit -n 12`` overlapped a
Flash-Next A/B load, workers reached 6-14 GB RSS and the host swapped 56 GB. Usage: ``ci_guard.py [STATUS_FILE]`` (default: runs gpuq status); ``ci_guard.py --describe`` prints the probe line.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

RUNNING_M5 = re.compile(r"^\s*running\s+device=m5\b", re.M)


def running_on_m5(status_text: str) -> list[str]:
    return [line.strip() for line in status_text.splitlines() if RUNNING_M5.match(line)]


def gpuq_status_text() -> tuple[int, str]:
    r = subprocess.run(
        [str(Path(__file__).with_name("gpuq")), "status"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return r.returncode, r.stdout


def describe() -> str:
    rc, text = gpuq_status_text()
    if rc != 0:  # cannot tell: refuse (fail closed)
        return f"m5 probe: busy (gpuq status failed rc {rc}; refusing)"
    busy = running_on_m5(text)
    if busy:
        return f"m5 probe: busy ({busy[0]})"
    return "m5 probe: idle (no running device=m5 job)"


def main(argv: list[str] | None = None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a == ["--describe"]:
        print(describe())
        return 0
    if a:
        text = Path(a[0]).read_text()
    else:
        rc, text = gpuq_status_text()
        if rc != 0:  # cannot tell: refuse (fail closed)
            print(
                f"ci-local: gpuq status failed (rc {rc}); not starting the unit suite outside gpuq",
                file=sys.stderr,
            )
            return 2
    busy = running_on_m5(text)
    if busy:
        print(
            "ci-local: a gpuq job is running on the M5; the unit suite outside gpuq would share its memory and GPU:",
            file=sys.stderr,
        )
        print("\n".join(f"  {b}" for b in busy[:5]), file=sys.stderr)
        print(
            "          submit it (scripts/dev/gpuq submit --label ci-local -- scripts/dev/ci-local [REF]) or run it on the M3 (scripts/dev/m3run).",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
