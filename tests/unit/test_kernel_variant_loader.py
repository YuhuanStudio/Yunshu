"""load_variant runs one kernel source as two modules with separate state and the caller's sibling imports."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

from yunshu_engine.arch.qwen35.kernels._variant import load_variant

PREFIX = "vlpkg_"


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    for key in [k for k in sys.modules if k.startswith(PREFIX)]:
        sys.modules.pop(key, None)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _build(root: Path) -> None:
    for pkg, helper_name in (("vlpkg_a", "a"), ("vlpkg_b", "b")):
        _write(root / pkg / "__init__.py", "")
        _write(root / pkg / "helper.py", f'NAME = "{helper_name}"\n')
    _write(
        root / "vlpkg_a" / "body.py",
        "from . import helper\n"
        "STATE = []\n"
        'SEEN = globals().get("VARIANT", "q8")\n'
        "VARIANT = SEEN\n",
    )
    _write(
        root / "vlpkg_b" / "body.py",
        "from yunshu_engine.arch.qwen35.kernels._variant import load_variant\n"
        f"load_variant(__name__, 'vlpkg_a', 'body', variant='q4', base_dir={str(root)!r})\n",
    )


def test_variant_is_a_separate_module_with_the_callers_helper(tree: Path) -> None:
    _build(tree)
    importlib.invalidate_caches()

    b = importlib.import_module("vlpkg_b.body")
    a = importlib.import_module("vlpkg_a.body")

    assert sys.modules["vlpkg_b.body"] is b
    assert b.helper.NAME == "b"
    assert a.helper.NAME == "a"
    assert b.SEEN == "q4"  # read by the source while it runs, not only after
    assert b.VARIANT == "q4"
    assert a.VARIANT == "q8"
    assert a.STATE is not b.STATE
    b.STATE.append(1)
    assert a.STATE == []


def test_monkeypatch_on_one_variant_does_not_reach_the_other(tree: Path) -> None:
    _build(tree)
    importlib.invalidate_caches()

    b = importlib.import_module("vlpkg_b.body")
    a = importlib.import_module("vlpkg_a.body")

    b._probe = "patched"  # type: ignore[attr-defined]
    assert not hasattr(a, "_probe")
    assert b._probe == "patched"  # type: ignore[attr-defined]


def test_failing_source_restores_the_caller_module(tree: Path) -> None:
    _write(tree / "vlpkg_c" / "__init__.py", "")
    _write(tree / "vlpkg_c" / "body.py", "raise RuntimeError('boom')\n")
    caller = ModuleType("vlpkg_d.body")
    caller.__package__ = "vlpkg_d"
    sys.modules["vlpkg_d.body"] = caller
    try:
        with pytest.raises(RuntimeError, match="boom"):
            load_variant("vlpkg_d.body", "vlpkg_c", "body", variant="q4", base_dir=tree)
        assert sys.modules["vlpkg_d.body"] is caller
    finally:
        sys.modules.pop("vlpkg_d.body", None)


def test_variant_kernels_get_a_distinct_name(tree: Path) -> None:
    """MLX caches metal kernels by name, so a non-q8 variant must not reuse the q8 names."""
    _write(tree / "vlpkg_a" / "__init__.py", "")
    _write(
        tree / "vlpkg_a" / "kern.py",
        "import mlx.core as mx\n"
        "def build():\n"
        '    return mx.fast.metal_kernel(name="k_one", input_names=["a"], output_names=["o"], source="o[0]=a[0];")\n',
    )
    _write(tree / "vlpkg_b" / "__init__.py", "")
    _write(
        tree / "vlpkg_b" / "kern.py",
        "from yunshu_engine.arch.qwen35.kernels._variant import load_variant\n"
        f"load_variant(__name__, 'vlpkg_a', 'kern', variant='q4', base_dir={str(tree)!r})\n",
    )
    importlib.invalidate_caches()
    seen: list[str] = []
    import mlx.core as mx

    real = mx.fast.metal_kernel
    mx.fast.metal_kernel = lambda name, *a, **k: seen.append(name)  # type: ignore[assignment]
    try:
        importlib.import_module("vlpkg_a.kern").build()
        importlib.import_module("vlpkg_b.kern").build()
    finally:
        mx.fast.metal_kernel = real  # type: ignore[assignment]
    assert seen == ["k_one", "k_one_q4"]
