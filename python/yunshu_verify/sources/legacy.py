"""`legacy:*`: every check of every old tool, read from the old tools' own registries (no hand copy).

These items exist so the migration is complete by construction: each must be mapped to a new test or excluded
before its tool is deleted. Once a tool is deleted its extractor goes with it.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, cast

from .. import REPO_ROOT
from ..items import Item
from . import assigned_literal, parse, read

RC_FILES = sorted((REPO_ROOT / "scripts/research").glob("route_checks*.py"))


def route_checks() -> tuple[list[tuple[str, bool, tuple[str, ...]]], dict[str, str]]:
    """(name, served, routes) of every `@check(...)` in scripts/research/route_checks*.py, and its EXEMPT table."""
    out: list[tuple[str, bool, tuple[str, ...]]] = []
    for f in RC_FILES:
        tree = ast.parse(f.read_text(), filename=str(f))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and getattr(dec.func, "id", "") == "check":
                    args: list[Any] = [
                        a.value for a in dec.args if isinstance(a, ast.Constant)
                    ]
                    served = next(
                        (
                            cast("Any", k.value).value
                            for k in dec.keywords
                            if k.arg == "served"
                        ),
                        True,
                    )
                    out.append((args[0], bool(served), tuple(args[1:])))
    exempt = assigned_literal(parse("scripts/research/route_checks.py"), "EXEMPT")
    return out, exempt


def _dict_keys(tree: ast.Module, name: str) -> list[str]:
    keys: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
            and isinstance(node.value, ast.Dict)
        ):  # an annotated table (``GATE_STAGES: dict[...] = {...}``) reads like a plain one
            keys += [
                cast("str", k.value)
                for k in node.value.keys
                if isinstance(k, ast.Constant)
            ]
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if (
                    isinstance(t, ast.Name)
                    and t.id == name
                    and isinstance(node.value, ast.Dict)
                ):
                    keys += [
                        cast("str", k.value)
                        for k in node.value.keys
                        if isinstance(k, ast.Constant)
                    ]
                if (
                    isinstance(t, ast.Subscript)
                    and getattr(t.value, "id", "") == name
                    and isinstance(t.slice, ast.Constant)
                ):
                    keys.append(cast("str", t.slice.value))
    return keys


def _it(id_: str, src: str, detail: str = "") -> Item:
    return Item(f"legacy:{id_}", "legacy", src, detail)


def extract() -> list[Item]:
    items: list[Item] = []
    checks, _ = route_checks()
    for name, served, routes in checks:
        items.append(
            _it(
                f"route_checks.{name}",
                "scripts/research/route_checks*.py",
                f"{'served' if served else 'error-path'}: {len(routes)} routes",
            )
        )
    for f in sorted((REPO_ROOT / "scripts/verify").glob("verify_*.py")):
        items.append(_it(f"verify.{f.stem}", f"scripts/verify/{f.name}"))
    reg = read("scripts/regression.py")
    for script in sorted(set(re.findall(r'\[PY, "(scripts/[^"]+\.py)"', reg))):
        if "/verify/verify_" not in script:
            items.append(
                _it(
                    f"regression.{script.rsplit('/', 1)[-1][:-3]}",
                    "scripts/regression.py",
                    script,
                )
            )
    gate = parse("scripts/release/gate_checks.py")
    for n in gate.body:
        if isinstance(n, ast.FunctionDef) and [a.arg for a in n.args.args] == [
            "a",
            "res",
        ]:
            items.append(_it(f"gate.{n.name}", "scripts/release/gate_checks.py"))
    for k in _dict_keys(parse("python/yunshu_verify/gate.py"), "GATE_STAGES"):
        items.append(
            _it(f"gate.stage.{k}", "python/yunshu_verify/gate.py", "release gate stage")
        )
    for b in assigned_literal(parse("scripts/research/fullcmp_run.py"), "BATCH_ORDER"):
        items.append(
            _it(f"fullcmp.{b}", "scripts/research/fullcmp_run.py", "comparison batch")
        )
    # the retired scripts/dev/m3sweep's keys: their plan now lives in python/yunshu_verify/m3sweep.py
    for k in _dict_keys(parse("python/yunshu_verify/m3sweep.py"), "PLAN"):
        items.append(_it(f"m3sweep.{k}", "python/yunshu_verify/m3sweep.py"))
    for c in assigned_literal(parse("scripts/research/model_family_check.py"), "CELLS"):
        items.append(_it(f"famcheck.{c}", "scripts/research/model_family_check.py"))
    for row in json.loads(read("scripts/dev/capmatrix.json"))["rows"]:
        items.append(
            _it(
                f"capmatrix.{row['id']}",
                "scripts/dev/capmatrix.json",
                row.get("desc", ""),
            )
        )
    for d, tag in (("scripts/realmodel", "realmodel"), ("scripts/bench", "bench")):
        for f in sorted((REPO_ROOT / d).glob("*.py")):
            if f.stem != "__init__":
                items.append(_it(f"{tag}.{f.stem}", f"{d}/{f.name}"))
    am = json.loads(read("python/yunshu_gateway/api_matrix.json"))
    wire = read("tests/unit/test_api_parity_wire.py")
    probes = sorted(
        {
            c["probe"]
            for f in am["features"].values()
            for c in f["cells"].values()
            if c.get("probe") and c["probe"] in wire
        }
    )
    for p in probes:
        items.append(
            _it(f"unit.api_parity_wire.{p}", "tests/unit/test_api_parity_wire.py")
        )
    return items
