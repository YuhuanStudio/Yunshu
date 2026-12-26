"""An idle process that looks like one of B-605's victims and writes down who ends it.

``signal_sentinel.py LOG [HOURS]`` sleeps and exits by itself. Start it the way a victim runs (the same interpreter,
under a shell as gpuq does) and read LOG after it is gone."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_common import signal_sender  # noqa: E402


def main() -> int:
    log = Path(sys.argv[1])
    hours = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
    if not signal_sender.watch(log):
        return 1
    end = time.monotonic() + hours * 3600
    while time.monotonic() < end:
        time.sleep(30)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
