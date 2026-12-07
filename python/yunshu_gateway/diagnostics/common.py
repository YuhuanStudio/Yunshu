"""Shared pieces of the doctor checks."""

from __future__ import annotations

import contextlib
import importlib.metadata
import subprocess
from dataclasses import dataclass
from pathlib import Path

from packaging.version import InvalidVersion, Version


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail
    detail: str
    fix: str = ""


def _sysctl(key: str) -> str:
    with contextlib.suppress(Exception):
        return subprocess.run(
            ["sysctl", "-n", key], capture_output=True, text=True, timeout=5
        ).stdout.strip()
    return ""


def _pkg(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _dir_bytes(d: Path) -> int:
    total = 0
    for f in d.rglob("*"):
        with contextlib.suppress(OSError):
            if f.is_file():
                total += f.stat().st_size
    return total


def _vkey(v: str) -> Version:
    """A comparable PEP 440 version (a final release sorts above its own .devN pre-release); an unparseable
    string falls back to its leading numeric parts."""
    try:
        return Version(v)
    except InvalidVersion:
        out = []
        for part in v.split("."):
            digits = "".join(ch for ch in part if ch.isdigit())
            if not digits:
                break
            out.append(int(digits))
        return Version(".".join(map(str, out)) or "0")


def _gib(n: float) -> str:
    return f"{n / 1024**3:.1f} GiB"
