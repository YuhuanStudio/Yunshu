"""Unified diffs for the console's tool rows and approvals."""

from __future__ import annotations

import difflib


def _lines(text: str) -> list[str]:
    """Lines that all end in a newline, so a changed last line does not run into the next one in the diff."""
    return [
        line if line.endswith("\n") else line + "\n" for line in text.splitlines(True)
    ]


def unified_new_file(path: str, content: str) -> str:
    return "".join(difflib.unified_diff([], _lines(content), "/dev/null", path))


def unified_replace(path: str, old: str, new: str) -> str:
    return "".join(difflib.unified_diff(_lines(old), _lines(new), path, path))
