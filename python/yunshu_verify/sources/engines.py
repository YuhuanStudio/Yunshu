"""Engine kinds, architecture families, diffusion pipelines and custom kernels, read statically."""

from __future__ import annotations

import ast
from typing import cast

from .. import REPO_ROOT
from ..items import Item
from . import parse

MM = "python/yunshu_engine/model_manager.py"
REG = "python/yunshu_engine/arch/registry.py"
PIPE = "python/yunshu_engine/image_pipeline.py"
KERNELS = "python/yunshu_engine/kernels"

# Written, evidenced exclusions for kinds the engine recognises but does not serve.
KIND_NOT_SERVED = {
    "VIDEO": (
        "unimplemented-gap",
        "model_manager.py: 'Video is not served; the model is recognised so loading it fails with a clear message'",
    ),
}


def extract_engine_kinds() -> list[Item]:
    tree = parse(MM)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ModelType":
            names = [
                t.id
                for st in node.body
                if isinstance(st, ast.Assign)
                for t in st.targets
                if isinstance(t, ast.Name)
            ]
            return [
                Item(f"engine:{n}", "engine", MM, "ModelType", KIND_NOT_SERVED.get(n))
                for n in names
            ]
    raise RuntimeError("ModelType enum not found")


def extract_arch() -> list[Item]:
    tree = parse(REG)
    names = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", "") == "ArchEntry"
            and node.args
        ):
            names.append(ast.literal_eval(node.args[0]))
    return [Item(f"arch:{n}", "arch", REG, "arch package") for n in sorted(set(names))]


def extract_pipelines() -> list[Item]:
    tree = parse(PIPE)
    names: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", "") == "register_pipeline"
            and node.args
        ):
            a = node.args[0]
            if isinstance(a, ast.Constant):
                names.append(cast("str", a.value))
    return [
        Item(f"pipeline:{n}", "pipeline", PIPE, "registered diffusion pipeline")
        for n in sorted(set(names))
    ]


def extract_kernels() -> list[Item]:
    root = REPO_ROOT / KERNELS
    names = sorted(
        {p.stem for p in root.glob("*.py") if p.stem != "__init__"}
        | {p.name for p in root.iterdir() if p.is_dir() and p.name != "__pycache__"}
    )
    return [
        Item(f"kernel:{n}", "kernel", f"{KERNELS}/{n}", "custom Metal kernel module")
        for n in names
    ]
