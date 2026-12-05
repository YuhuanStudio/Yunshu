"""Audit of the path census's REAL_DIFFERENCES (MS-147): each entry named as a real, reasoned difference between two code paths
carries an owner, what kind of pin test proves it, and whether that pin names the entry. The table is ``real_differences.toml``;
``computed()`` re-derives the facts from the tests, and a unit test fails when the two disagree or an entry has no row."""

from __future__ import annotations

import ast
import re
import tomllib
from typing import cast

from . import PACKAGE_DIR, REPO_ROOT

TABLE = PACKAGE_DIR / "real_differences.toml"
CENSUS = REPO_ROOT / "tests" / "unit" / "test_path_census.py"
VERDICTS = ("real", "weak-pin")


def entries() -> dict[str, tuple[str, str, str]]:
    tree = ast.parse(CENSUS.read_text(encoding="utf-8"))
    for n in tree.body:
        if (
            isinstance(n, ast.AnnAssign)
            and getattr(n.target, "id", "") == "REAL_DIFFERENCES"
        ):
            return cast(
                "dict[str, tuple[str, str, str]]",
                ast.literal_eval(cast(ast.expr, n.value)),
            )
    raise RuntimeError("REAL_DIFFERENCES not found in test_path_census.py")


def pin_kind(text: str) -> str:
    """``behaviour`` (the pin runs MLX), ``source-text`` (CPU test that compares kernel / plan source), else ``structure``."""
    if re.search(r"^\s*(import|from) mlx|\bmx\.", text, re.M):
        return "behaviour"
    if re.search(r"getsource|read_text|_SOURCE|\.source\b", text):
        return "source-text"
    return "structure"


def computed() -> dict[str, dict]:
    out = {}
    for key, (mech, _reason, pin) in entries().items():
        _file, qual = key.split("::", 1)
        text = (REPO_ROOT / pin).read_text(encoding="utf-8")
        last = qual.split(".")[-1].lstrip("_")
        out[key] = {
            "mechanism": mech,
            "pin": pin,
            "pin_kind": pin_kind(text),
            "names_entry": last in text,
        }
    return out


def load() -> dict[str, dict]:
    doc = tomllib.loads(TABLE.read_text(encoding="utf-8"))
    return {r["key"]: r for r in doc.get("row", [])}
