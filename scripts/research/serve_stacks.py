"""``yunshu_cli`` with every thread's Python stack written to stderr on SIGUSR1 (a stall sampler for served cells).

python scripts/research/serve_stacks.py serve --model DIR --port N     (then ``kill -USR1 <pid>`` while a stall runs)
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)
if __name__ == "__main__":
    _hermetic.scrub(in_place=True)

import faulthandler
import runpy
import signal
import sys

if __name__ == "__main__":
    faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
    sys.argv[0] = "yunshu_cli"
    runpy.run_module("yunshu_cli", run_name="__main__", alter_sys=True)
