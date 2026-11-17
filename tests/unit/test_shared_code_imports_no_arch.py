"""Shared code (``yunshu_engine/blocks`` and ``yunshu_engine/kernels``) does not import an arch package.

``yunshu_engine/arch`` holds the family declarations; the shared blocks and kernels must not depend on a family.
A shared module that reaches into ``yunshu_engine.arch`` (module level or inside a function) couples the shared
path to one family. The known sites are listed in ``ALLOW`` with a reason (REF-GUARD-ARCH). The allowlist may only
shrink: a new import fails, and a removed import fails too until its entry is lowered or deleted.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PY = Path(__file__).resolve().parents[2] / "python"
PACKAGE_ROOT = "yunshu_engine"
SHARED_DIRS = ("yunshu_engine/blocks", "yunshu_engine/kernels")
ARCH = "yunshu_engine.arch"

# file under python/ -> (number of import nodes that reach yunshu_engine.arch, reason). Counts may only go down.
ALLOW: dict[str, tuple[int, str]] = {
    "yunshu_engine/kernels/window_rows.py": (
        1,
        "shared block reaches an arch module; move the call behind LoadHooks / a registry hook (REF-GUARD-ARCH)",
    ),
    "yunshu_engine/kernels/lane_layers.py": (
        1,
        "shared block reaches an arch module; move the call behind LoadHooks / a registry hook (REF-GUARD-ARCH)",
    ),
    "yunshu_engine/kernels/batch_invariant.py": (
        2,
        "shared block reaches an arch module; move the call behind LoadHooks / a registry hook (REF-GUARD-ARCH)",
    ),
}


def _is_arch(module: str) -> bool:
    return module == ARCH or module.startswith(ARCH + ".")


def _package_of(rel: str) -> list[str]:
    """Dotted package parts of a file path relative to python/ (``yunshu_engine/blocks/x.py`` -> blocks)."""
    parts = Path(rel).with_suffix("").parts
    return list(parts[:-1])


def _resolve(rel: str, level: int, module: str | None) -> str:
    """Absolute dotted module for a relative import at ``level`` in file ``rel`` (level 0 is absolute)."""
    tail = module.split(".") if module else []
    if level == 0:
        return ".".join(tail)
    package = _package_of(rel)
    base = package[: len(package) - (level - 1)] if level - 1 <= len(package) else []
    return ".".join(base + tail)


def _arch_imports(rel: str, base: Path = PY) -> list[tuple[int, str]]:
    """Every import node (module level or nested) whose target is yunshu_engine.arch or below.

    Returns ``(line, resolved module)`` per node; ``from ..arch import x`` resolves to the arch package and
    ``from yunshu_engine import arch`` resolves to ``yunshu_engine.arch``. One node counts once.
    """
    tree = ast.parse((base / rel).read_text(), filename=rel)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_arch(alias.name):
                    hits.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            target = _resolve(rel, node.level, node.module)
            if _is_arch(target):
                hits.append((node.lineno, target))
            elif any(alias.name == "arch" and _is_arch(f"{target}.arch") for alias in node.names):
                hits.append((node.lineno, f"{target}.arch"))
    return hits


def _shared_files() -> list[str]:
    out: list[str] = []
    for d in SHARED_DIRS:
        for p in sorted((PY / d).rglob("*.py")):
            rel = p.relative_to(PY).as_posix()
            if rel.startswith(f"{PACKAGE_ROOT}/arch/"):
                continue
            out.append(rel)
    return out


def _actual() -> dict[str, list[tuple[int, str]]]:
    actual: dict[str, list[tuple[int, str]]] = {}
    for rel in _shared_files():
        hits = _arch_imports(rel)
        if hits:
            actual[rel] = hits
    return actual


def test_shared_code_arch_imports_only_shrink() -> None:
    actual = _actual()
    counts = {k: len(v) for k, v in actual.items()}
    allowed = {k: v[0] for k, v in ALLOW.items()}
    new = {k: n for k, n in counts.items() if n > allowed.get(k, 0)}
    stale = {k: n for k, n in allowed.items() if counts.get(k, 0) < n}
    sites = {k: actual[k] for k in new}
    assert not new, (
        "shared block/kernel imports an arch package (move the call behind a registry hook, or allowlist "
        f"with a reason): {new}; sites (line, module): {sites}"
    )
    assert not stale, f"allowlist entries no longer in the code (delete or lower them): {stale}"


def test_row_exact_calls_the_registered_provider_in_row_chunks() -> None:
    import mlx.core as mx
    import mlx.nn as nn

    from yunshu_engine.blocks import linear as shared_linear

    lin = nn.QuantizedLinear(64, 8, bias=False, group_size=64, bits=4)
    seen: list[int] = []

    def stub(layer: object, rows: mx.array) -> mx.array:
        assert layer is lin
        seen.append(int(rows.shape[0]))
        return mx.zeros((int(rows.shape[0]), 8))

    previous = shared_linear._QUANTIZED_LINEAR
    shared_linear.register_quantized_linear(stub)
    try:
        out = shared_linear.row_exact(lin, mx.zeros((10, 64)))
    finally:
        shared_linear._QUANTIZED_LINEAR = previous
    assert seen == [shared_linear.ROWS_PER_CALL, 10 - shared_linear.ROWS_PER_CALL]
    assert out.shape == (10, 8)


def test_row_exact_without_a_registered_provider_fails_loudly() -> None:
    import mlx.core as mx
    import mlx.nn as nn

    from yunshu_engine.blocks import linear as shared_linear

    lin = nn.QuantizedLinear(64, 8, bias=False, group_size=64, bits=4)
    previous = shared_linear._QUANTIZED_LINEAR
    shared_linear._QUANTIZED_LINEAR = None
    try:
        raised = False
        try:
            shared_linear.row_exact(lin, mx.zeros((2, 64)))
        except RuntimeError:
            raised = True
    finally:
        shared_linear._QUANTIZED_LINEAR = previous
    assert raised


def test_base_load_hooks_register_the_row_exact_projection() -> None:
    from yunshu_engine.arch.manifest import LoadHooks
    from yunshu_engine.arch.qwen35.kernels.omlx import row_exact_qmv
    from yunshu_engine.blocks import linear as shared_linear

    previous = shared_linear._QUANTIZED_LINEAR
    try:
        LoadHooks().install_kernels()
        assert shared_linear._QUANTIZED_LINEAR is row_exact_qmv.quantized_linear
    finally:
        shared_linear._QUANTIZED_LINEAR = previous


def test_every_allow_entry_has_a_reason() -> None:
    assert all(r.strip() for _, r in ALLOW.values())


def test_mlp_block_fused_moe_comes_from_the_registered_provider(monkeypatch) -> None:
    import pytest

    from yunshu_engine.arch.qwen35 import forward
    from yunshu_engine.blocks import mlp as blocks_mlp

    assert forward._project is blocks_mlp._project and forward._cat is blocks_mlp._cat
    monkeypatch.setitem(blocks_mlp._PROVIDERS, "fused_moe", None)  # restored at teardown
    del blocks_mlp._PROVIDERS["fused_moe"]
    x = object()
    dense, routed = blocks_mlp.DenseMLP(object()), blocks_mlp.RoutedMoE(object())
    with pytest.raises(RuntimeError, match="fused_moe provider"):
        dense.fused(x)
    with pytest.raises(RuntimeError, match="fused_moe provider"):
        routed.fused(x)
    calls: list = []

    def stub(mlp, x2d):
        calls.append((mlp, x2d))
        return ("stub", None)

    blocks_mlp.register_fused_moe(stub)
    assert dense.fused(x) == ("stub", None) and routed.fused(x) == ("stub", None)
    assert calls == [(dense.mlp, x), (routed.mlp, x)]


def test_int8_tile_and_lane_virtual_have_no_arch_import() -> None:
    for rel in ("yunshu_engine/kernels/int8_tile.py", "yunshu_engine/kernels/lane_virtual.py"):
        assert _arch_imports(rel) == [], rel


def test_int8_tile_provider_is_registered_and_fails_loud_when_missing(monkeypatch) -> None:
    pytest.importorskip("mlx.core")
    from yunshu_engine.kernels import int8_tile

    monkeypatch.setattr(int8_tile, "_TREE_VERIFY", None)
    with pytest.raises(RuntimeError, match="no tree_verify provider"):
        int8_tile._tree_verify()
    with pytest.raises(RuntimeError, match="no tree_verify provider"):
        int8_tile.install()
    stub = object()
    int8_tile.register_tree_verify(stub)
    assert int8_tile._tree_verify() is stub


def test_lane_virtual_provider_is_registered_and_fails_loud_when_missing(monkeypatch) -> None:
    pytest.importorskip("mlx.core")
    from yunshu_engine.kernels import lane_virtual

    monkeypatch.setattr(lane_virtual, "_QWEN4_FIRST_MODULE", None)
    with pytest.raises(RuntimeError, match="no Qwen4 module provider"):
        lane_virtual._qwen4_first_module("language")
    seen: list[str] = []
    lane_virtual.register_qwen4_first_module(lambda sub: seen.append(sub) or None)
    assert lane_virtual._qwen4_first_module("language") is None
    assert seen == ["language"]


def test_arch_import_resolution_handles_relative_and_absolute_forms(tmp_path: Path) -> None:
    assert _resolve("yunshu_engine/blocks/x.py", 2, "arch.qwen35") == "yunshu_engine.arch.qwen35"
    assert _resolve("yunshu_engine/blocks/x.py", 1, "arch") == "yunshu_engine.blocks.arch"
    assert _resolve("yunshu_engine/blocks/x.py", 0, "yunshu_engine.arch.qwen4") == "yunshu_engine.arch.qwen4"
    assert _is_arch("yunshu_engine.arch") and _is_arch("yunshu_engine.arch.qwen35")
    assert not _is_arch("yunshu_engine.archive") and not _is_arch("yunshu_engine.blocks")
    probe = tmp_path / "yunshu_engine" / "blocks"
    probe.mkdir(parents=True)
    (probe / "probe.py").write_text(
        "from yunshu_engine import arch\n"
        "def f():\n"
        "    from ..arch.qwen35 import x\n"
    )
    hits = _arch_imports("yunshu_engine/blocks/probe.py", base=tmp_path)
    assert [m for _, m in hits] == ["yunshu_engine.arch", "yunshu_engine.arch.qwen35"]
