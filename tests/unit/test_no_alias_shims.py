"""The sys.modules alias shims left by the arch moves (MODV2 A3/A4) are gone and nothing reaches the old names.

Frozen list: every old top-level module name the moves left behind. A name may only be added back to ``GONE`` never removed;
the scan reads python/, tests/ and scripts/ for the dotted name, a relative import of it and a quoted path to its file, so a
string-built import (importlib, a hook table) is caught as well as a literal ``import``.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GONE = {
    # old top-level name -> where it lives now
    "ple_ssd": "yunshu_engine.arch.qwen4.ple_ssd",
    "ple_prepare": "yunshu_engine.arch.qwen4.ple_prepare",
    "ple_parallel": "yunshu_engine.arch.qwen4.ple_parallel",
}
SCANNED = [ROOT / "python", ROOT / "tests", ROOT / "scripts"]


def _sources():
    for base in SCANNED:
        for path in base.rglob("*.py"):
            if "__pycache__" in path.parts or path == Path(__file__).resolve():
                continue
            yield path, path.read_text(errors="replace")


@pytest.mark.parametrize("old", sorted(GONE))
def test_the_old_module_file_is_deleted(old):
    assert not (ROOT / "python" / "yunshu_engine" / f"{old}.py").exists()


@pytest.mark.parametrize("old", sorted(GONE))
def test_the_old_name_no_longer_imports(old):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"yunshu_engine.{old}")


@pytest.mark.parametrize("old", sorted(GONE))
def test_the_new_home_still_imports(old):
    pytest.importorskip("mlx.core")
    importlib.import_module(GONE[old])


def _relative_pattern(path: Path, old: str):
    """A relative import that resolves to ``yunshu_engine.<old>`` from this file, or None when the file cannot reach it that way."""
    package = ROOT / "python" / "yunshu_engine"
    try:
        depth = len(path.relative_to(package).parts) - 1  # packages below yunshu_engine
    except ValueError:
        return None
    dots = r"\." * (depth + 1)
    return re.compile(rf"from\s+{dots}\s*{old}\b|from\s+{dots}\s+import\s+{old}\b")


@pytest.mark.parametrize("old", sorted(GONE))
def test_nothing_reaches_the_old_name(old):
    dotted = re.compile(rf"yunshu_engine\.{old}\b")
    path_string = re.compile(rf"yunshu_engine/{old}\.py")
    hits = []
    for path, text in _sources():
        patterns = [dotted, path_string]
        relative = _relative_pattern(path, old)
        if relative is not None:
            patterns.append(relative)
        for pattern in patterns:
            if pattern.search(text):
                hits.append(f"{path.relative_to(ROOT)}: {pattern.pattern}")
    assert not hits, hits


def test_a_relative_import_inside_the_arch_package_is_not_mistaken_for_the_old_name():
    inside = ROOT / "python" / "yunshu_engine" / "arch" / "qwen4" / "__init__.py"
    assert (
        _relative_pattern(inside, "ple_prepare").search(
            "from . import ple_prepare as PREPARE"
        )
        is None
    )
    top = ROOT / "python" / "yunshu_engine" / "vlm_engine.py"
    assert (
        _relative_pattern(top, "ple_prepare").search("from . import ple_prepare")
        is not None
    )
    assert (
        _relative_pattern(top, "ple_prepare").search("from .ple_prepare import x")
        is not None
    )
    one_deep = ROOT / "python" / "yunshu_engine" / "serving" / "x.py"
    assert (
        _relative_pattern(one_deep, "ple_ssd").search("from ..ple_ssd import y")
        is not None
    )
