"""List module-level ALL_CAPS scalar constants (numeric or str) under a source tree.

Report-only: exits 0 always.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")


def _scalar_value(node: ast.AST) -> object | None:
    """Return the constant value for int/float/str (or -int/-float), else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
        if isinstance(node.value, bool):
            return None
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value
    return None


def _module_constants(path: Path, root: Path) -> list[dict]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[dict] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                continue
            name = stmt.targets[0].id
            value_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            value_node = stmt.value
            if value_node is None:
                continue
        else:
            continue
        if not NAME_RE.match(name):
            continue
        value = _scalar_value(value_node)
        if value is None:
            continue
        out.append(
            {
                "file": path.relative_to(root).as_posix(),
                "line": stmt.lineno,
                "name": name,
                "value": value,
            }
        )
    return out


def audit(root: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rows.extend(_module_constants(path, root))
    rows.sort(key=lambda r: (r["file"], r["line"]))
    return rows


ALLOWLIST = Path(__file__).with_name(
    "allcaps_allowlist.json"
)  # {"file:NAME": "reason"}; shrink-only (tests/unit/test_allcaps_audit.py)
SETTINGS_FILE = "yunshu_engine/settings.py"


def registered_names(rows: list[dict]) -> set[str]:
    """Constants that are a registered setting itself: a string value naming a YUNSHU_* setting, or anything defined in settings.py."""
    return {
        f"{r['file']}:{r['name']}"
        for r in rows
        if r["file"] == SETTINGS_FILE
        or (isinstance(r["value"], str) and r["value"].startswith("YUNSHU_"))
    }


def unowned(rows: list[dict], allow: dict[str, str]) -> list[dict]:
    """Constants neither registered in settings.py nor in the allowlist: the ones with no owner and no reason."""
    reg = registered_names(rows)
    return [
        r
        for r in rows
        if f"{r['file']}:{r['name']}" not in reg
        and f"{r['file']}:{r['name']}" not in allow
    ]


def load_allowlist(path: Path = ALLOWLIST) -> dict[str, str]:
    return json.loads(path.read_text()) if path.exists() else {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--json", action="store_true", help="print the list as JSON")
    parser.add_argument(
        "--unowned",
        action="store_true",
        help="only constants not registered in settings.py and not in the allowlist",
    )
    parser.add_argument(
        "--write-allowlist",
        action="store_true",
        help="write every unowned constant into the allowlist with reason 'unreviewed' (a one-time baseline)",
    )
    args = parser.parse_args(argv)

    rows = audit(args.root)
    if args.write_allowlist:
        allow = load_allowlist()
        for r in unowned(rows, allow):
            allow[f"{r['file']}:{r['name']}"] = "unreviewed: PM-SWEEP-411 baseline"
        ALLOWLIST.write_text(json.dumps(dict(sorted(allow.items())), indent=1) + "\n")
        print(f"allowlist: {len(allow)} entries")
        return 0
    if args.unowned:
        rows = unowned(rows, load_allowlist())
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0

    for r in rows:
        print(f"{r['file']}:{r['line']}\t{r['name']}\t{r['value']!r}")
    per_file = Counter(r["file"] for r in rows)
    print()
    for f in sorted(per_file):
        print(f"{per_file[f]}\t{f}")
    print(f"total: {len(rows)} constants in {len(per_file)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
