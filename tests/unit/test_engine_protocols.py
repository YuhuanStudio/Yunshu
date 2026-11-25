"""The engine Protocols (``engine_protocols``) stay in step with ``Engine`` and its mixins: every
member exists, is a property exactly when the protocol says so, is async when the protocol says so,
and takes the same parameter names. Read from source, so this needs no MLX."""

from __future__ import annotations

import ast
import pathlib

ENGINE_DIR = pathlib.Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
ENGINE_FILES = [
    "engine.py",
    "engine_load.py",
    "engine_media.py",
    "engine_stats.py",
    "engine_prompt.py",
    "engine_generate.py",
]


def _members(
    path: pathlib.Path, only: str | None = None
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    out: dict = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ClassDef) and (
            only is None or node.name == only or node.name.endswith("Mixin")
        ):
            for m in node.body:
                if isinstance(m, ast.FunctionDef | ast.AsyncFunctionDef):
                    out.setdefault(m.name, m)
    return out


def _is_property(fn) -> bool:
    return any(
        isinstance(d, ast.Name) and d.id == "property" for d in fn.decorator_list
    )


def _params(fn) -> list[str]:
    a = fn.args
    return (
        [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
        + (["*" + a.vararg.arg] if a.vararg else [])
        + (["**" + a.kwarg.arg] if a.kwarg else [])
    )


def _has_yield(fn) -> bool:
    return any(isinstance(n, ast.Yield | ast.YieldFrom) for n in ast.walk(fn))


def _engine_members():
    out: dict = {}
    for f in ENGINE_FILES:
        for name, fn in _members(ENGINE_DIR / f, "Engine").items():
            out.setdefault(name, fn)
    return out


def _protocol_members(*, pool: bool) -> dict:
    tree = ast.parse((ENGINE_DIR / "engine_protocols.py").read_text())
    proto: dict = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and (node.name == "ModelPool") == pool:
            for m in node.body:
                if isinstance(m, ast.FunctionDef | ast.AsyncFunctionDef):
                    proto[m.name] = m
    return proto


def test_every_protocol_member_matches_engine():
    proto = _protocol_members(pool=False)
    assert len(proto) >= 14
    engine = _engine_members()
    bad = []
    for name, spec in proto.items():
        impl = engine.get(name)
        if impl is None:
            bad.append(f"{name}: missing on Engine")
            continue
        if _is_property(spec) != _is_property(impl):
            bad.append(f"{name}: property mismatch")
        if isinstance(spec, ast.AsyncFunctionDef) != (
            isinstance(impl, ast.AsyncFunctionDef) and not _has_yield(impl)
        ):
            bad.append(f"{name}: async mismatch")
        if _params(spec) != _params(impl):
            bad.append(f"{name}: parameters {_params(spec)} != {_params(impl)}")
    assert bad == []


def test_every_model_pool_member_matches_model_manager():
    proto = _protocol_members(pool=True)
    assert len(proto) >= 15
    manager = _members(ENGINE_DIR / "model_manager.py", "ModelManager")
    bad = []
    for name, spec in proto.items():
        impl = manager.get(name)
        if impl is None:
            bad.append(f"{name}: missing on ModelManager")
            continue
        if isinstance(spec, ast.AsyncFunctionDef) != isinstance(
            impl, ast.AsyncFunctionDef
        ):
            bad.append(f"{name}: async mismatch")
        if _params(spec) != _params(impl):
            bad.append(f"{name}: parameters {_params(spec)} != {_params(impl)}")
    assert bad == []
