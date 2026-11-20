"""MLX caches a metal kernel by name: two kernels with one name and different source silently share the first build.

Static guard: a literal ``name=`` given to ``metal_kernel`` may appear in two places only with the same ``source``
expression. f-string / computed names are skipped.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "python"


def _kernel_calls(tree: ast.AST):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", None) == "metal_kernel"
        ):
            yield node


def _literal_name(node: ast.Call) -> str | None:
    for kw in node.keywords:
        if kw.arg == "name":
            v = kw.value
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                return v.value
            if (
                isinstance(v, ast.BinOp)
                and isinstance(v.left, ast.Constant)
                and isinstance(v.left.value, str)
            ):
                return v.left.value  # "prefix" + suffix
    return None


def _source_text(node: ast.Call) -> str:
    for kw in node.keywords:
        if kw.arg == "source":
            return ast.dump(kw.value)
    return ""


def collect(root: Path = ROOT) -> dict[str, set[str]]:
    by_name: dict[str, set[str]] = defaultdict(set)
    for path in root.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for call in _kernel_calls(tree):
            name = _literal_name(call)
            if name:
                by_name[name].add(_source_text(call))
    return by_name


def test_same_kernel_name_means_same_source():
    bad = sorted(n for n, srcs in collect().items() if len(srcs) > 1)
    assert not bad, (
        f"metal_kernel names with different sources (MLX caches by name): {bad}"
    )


def test_guard_detects_a_collision(tmp_path):
    (tmp_path / "a.py").write_text('mx.fast.metal_kernel(name="k", source=A)\n')
    (tmp_path / "b.py").write_text('mx.fast.metal_kernel(name="k", source=B)\n')
    assert [n for n, s in collect(tmp_path).items() if len(s) > 1] == ["k"]
