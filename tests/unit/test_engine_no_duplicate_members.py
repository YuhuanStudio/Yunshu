"""A class body defines each method / property once (the later definition silently wins)."""

from __future__ import annotations

import ast
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
FILES = sorted(ENGINE_DIR.glob("engine*.py")) + [ENGINE_DIR / "modality_engine.py"]


def test_no_class_in_the_engine_modules_defines_a_member_twice():
    dups = []
    for path in FILES:
        for cls in ast.walk(ast.parse(path.read_text())):
            if not isinstance(cls, ast.ClassDef):
                continue
            seen: set[str] = set()
            for node in cls.body:
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                    setter = any(
                        isinstance(d, ast.Attribute) and d.attr in ("setter", "deleter")
                        for d in node.decorator_list
                    )
                    if node.name in seen and not setter:
                        dups.append(f"{path.name}:{cls.name}.{node.name}")
                    seen.add(node.name)
    assert not dups, dups
