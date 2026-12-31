"""CPU preflight: an arm's tree must target the MLX build of the venv it runs in (its own Metal kernels are compiled against that MLX).

A base that predates the MLX main pin (merge daa44f789) run in the shared venv (MLX main) fails at the first kernel compile
(``nax_prefill_lane_tgp_impl`` 13 vs 14 args); docs/guides/MLX_PIN.md after the job has held a GPU slot: refuse at submit instead.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

PIN_MERGE = "daa44f789"


def tree_pin(tree: Path) -> str | None:
    """The ``[tool.uv.sources] mlx`` git rev of the tree's pyproject.toml, None when the tree has no pin."""
    try:
        data = tomllib.loads((tree / "pyproject.toml").read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return None
    src = (data.get("tool", {}).get("uv", {}).get("sources", {}) or {}).get("mlx")
    rev = src.get("rev") if isinstance(src, dict) else None
    return str(rev) if rev else None


def tree_release(tree: Path) -> str | None:
    """The exact ``mlx==X`` requirement of the tree's pyproject.toml (a tree on the official release), else None."""
    try:
        data = tomllib.loads((tree / "pyproject.toml").read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return None
    for req in data.get("project", {}).get("dependencies", []):
        m = re.fullmatch(r"mlx==([0-9][0-9.a-z]*)", req.strip())
        if m:
            return m.group(1)
    return None


def venv_mlx(python: str | None = None) -> tuple[str | None, str | None]:
    """(version, build commit) of the MLX installed for ``python``, read from package metadata without importing MLX (no GPU).
    The commit is the local version suffix of a main build (``0.32.5.dev20261119+14dc9c673``), None for a release."""
    r = subprocess.run(
        [
            python or sys.executable,
            "-c",
            "import importlib.metadata as m;print(m.version('mlx'))",
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return None, None
    v = r.stdout.strip()
    m = re.search(r"\+([0-9a-f]{7,40})", v)
    return v, (m.group(1) if m else None)


def mismatch(
    name: str,
    commit: str,
    tree: Path,
    python: str | None = None,
    venv: tuple[str | None, str | None] | None = None,
) -> str | None:
    """A refusal message when the tree's MLX pin differs from the venv's MLX build, else None."""
    pin = tree_pin(tree)
    version, built = venv if venv is not None else venv_mlx(python)
    if version is None:
        return None  # the venv has no readable MLX: not this check's business
    release = tree_release(tree) if pin is None else None
    if release:
        if version == release:
            return None
        return (
            f"{name} {commit[:9]} requires mlx=={release}; the venv it runs in has mlx {version}. Use an arm venv with the "
            "matching mlx (own-venv marker; see docs/guides/VERIFICATION.md)"
        )
    if pin is None and built is None:
        return None
    if pin and built and (pin.startswith(built) or built.startswith(pin[: len(built)])):
        return None
    what = f"pins MLX {pin[:9]}" if pin else "has no MLX main pin (it predates it)"
    return (
        f"{name} {commit[:9]} {what}; the venv it runs in has mlx {version}. Its own Metal kernels target the MLX it pins, so they fail to "
        f"compile against this one. Use a {name} at or after {PIN_MERGE} (the MLX main pin), or an arm venv with the matching mlx "
        "(own-venv marker; see docs/guides/MLX_PIN.md)"
    )
