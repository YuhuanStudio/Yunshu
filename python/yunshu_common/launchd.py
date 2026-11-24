"""``launchctl print`` output parsing, shared by the CLI service commands and the admin API."""

from __future__ import annotations

import re


def parse_print(text: str) -> dict:
    """pid / state / last exit code from ``launchctl print`` output."""
    out: dict = {}
    for key, pattern in (
        ("pid", r"^\s*pid = (\d+)"),
        ("state", r"^\s*state = (\S+)"),
        ("last_exit_code", r"^\s*last exit code = (.+)$"),
    ):
        m = re.search(pattern, text, re.MULTILINE)
        if m:
            out[key] = int(m.group(1)) if key == "pid" else m.group(1).strip()
    return out
