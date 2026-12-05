"""Run ``ps`` and decode its output without ever raising UnicodeDecodeError.

A process with a non-UTF-8 name makes ``ps`` print invalid UTF-8; a plain ``text=True`` read of that raised
UnicodeDecodeError and crashed the gpuq daemon and every caller. Every ``ps`` call goes through ``ps_run``.
"""

from __future__ import annotations

import subprocess
from typing import cast


def ps_run(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    """``subprocess.run(args)`` with captured text output; undecodable bytes become U+FFFD."""
    return subprocess.run(
        args, capture_output=True, text=True, errors="replace", **kwargs
    )


def ps_stdout(args: list[str], **kwargs) -> str:
    """Like ``ps_run`` but raises ``CalledProcessError`` on a non-zero exit and returns stdout."""
    proc = ps_run(args, **kwargs)
    proc.check_returncode()
    return cast(str, proc.stdout)
