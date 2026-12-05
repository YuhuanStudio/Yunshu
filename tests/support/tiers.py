"""Which tier a unit-test file belongs to: ``cpu`` (runs on any host, no MLX), ``mlx`` (imports MLX, directly or through a package under
python/ that does at import time), ``e2e`` (drives a whole app / server: ASGI client, fullcmp chains) or ``gpu`` (real GPU / M5 / real-model
marks). The rule is static and shared by the conftest (it adds the marker) and ``scripts/dev/test_tiers.py`` (it lists the tiers), so what
runs where is one function, not a convention (MS-153).

Order of precedence: gpu, e2e, mlx, cpu. A test file is in exactly one tier; every collected test carries that marker.
"""

from __future__ import annotations

import ast
import re
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PYTHON = REPO / "python"
TIERS = ("cpu", "mlx", "e2e", "gpu")
_MLX_ROOTS = ("mlx", "mlx_lm", "mlx_vlm", "mlx_audio")
_GPU_MARK = re.compile(
    r"pytest\.mark\.(gpu|m5_gpu|integration)\b|pytestmark\s*=.*\b(gpu|m5_gpu|integration)\b"
)
_E2E_TEXT = re.compile(r"fullcmp_e2e|ASGITransport|\bTestClient\b|AsyncClient\(\s*app=")


def _module_path(name: str) -> Path | None:
    parts = name.split(".")
    base = PYTHON.joinpath(*parts)
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def _top_level_imports(tree: ast.AST, pkg: str) -> set[str]:
    """Module names imported at module level (also inside module-level if / try), never inside a def / lambda."""
    out: set[str] = set()

    def walk(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Import):
                out.update(a.name for a in child.names)
            elif isinstance(child, ast.ImportFrom):
                if child.level:
                    base = pkg.split(".")
                    base = (
                        base[: len(base) - (child.level - 1)]
                        if child.level > 1
                        else base
                    )
                    mod = ".".join([*base, child.module] if child.module else base)
                else:
                    mod = child.module or ""
                out.add(mod)
                out.update(f"{mod}.{a.name}" for a in child.names)
            else:
                walk(child)

    walk(tree)
    return out


@cache
def touches_mlx(module: str) -> bool:
    """True when importing ``module`` (a name under python/) imports MLX at import time."""
    stack, seen = [module], set()
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        if name.split(".")[0] in _MLX_ROOTS:
            return True
        # importing a.b.c also runs a/__init__ and a/b/__init__
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            sub = ".".join(parts[:i])
            if sub != name:
                stack.append(sub)
        path = _module_path(name)
        if path is None:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        pkg = name if path.name == "__init__.py" else name.rpartition(".")[0]
        for imp in _top_level_imports(tree, pkg):
            if imp.split(".")[0] in _MLX_ROOTS or _module_path(imp) is not None:
                stack.append(imp)
    return False


@cache
def tier_of(path: str) -> str:
    """The tier of one test file (absolute or repo-relative path)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    if _GPU_MARK.search(text) or "realmodel" in p.name:
        return "gpu"
    if "e2e" in p.name or _E2E_TEXT.search(text):
        return "e2e"
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return "cpu"
    # an import anywhere in the file counts (function-local imports and importorskip run inside the test), module-level is not enough
    names = {
        n.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for n in node.names
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
            names.update(f"{node.module}.{a.name}" for a in node.names)
    names |= set(re.findall(r"importorskip\(\s*[\"']([\w.]+)", text))
    names |= set(re.findall(r"import_module\(\s*[\"']([\w.]+)", text))
    if any(n.split(".")[0] in _MLX_ROOTS for n in names):
        return "mlx"
    if any(touches_mlx(n) for n in names if _module_path(n) is not None):
        return "mlx"
    return "cpu"
