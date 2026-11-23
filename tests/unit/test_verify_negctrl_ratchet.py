"""Ratchet: every executor kind needs one test function that runs it and asserts a FAIL verdict, or sits on the frozen BASELINE (shrink-only).

Per test function (AST). A function runs kind K when it uses a name imported from K's executor module, or names K as a cell kind
(``"kind": K``, ``kind=K``, ``executor(K)``). It asserts a FAIL verdict when an ``assert`` contains the literal ``"FAIL"``.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import executors  # noqa: E402

UNIT = ROOT / "tests" / "unit"
THIS_FILE = Path(__file__).resolve()

# Kinds still without a negative control: the VF-NEGCTRL work queue. Shrink only: a kind that gains a control must leave this list.
BASELINE: list[str] = [
    "agentic",
    "card_probe",
    "chat_contract",
    "cli_help",
    "compact_history",
    "engagement_case",
    "identity",
    "long_ladder",
    "modal_embed",
    "modality",
    "needle",
    "probe",
    "proxy",
    "reasoning_split",
    "round_profile",
    "sdk_case",
    "settings_contract",
    "speed",
    "tool_parse",
    "ws_case",
]


def _module_names(tree: ast.AST) -> dict[str, str]:
    """Local name -> executor module basename, from imports of yunshu_verify.executors[.mod]."""
    out: dict[str, str] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and (n.module or "").startswith(
            "yunshu_verify.executors"
        ):
            base = (n.module or "").split(".")
            for a in n.names:
                mod = base[2] if len(base) > 2 else a.name
                out[a.asname or a.name] = mod
        elif isinstance(n, ast.Import):
            for a in n.names:
                p = a.name.split(".")
                if a.name.startswith("yunshu_verify.executors.") and len(p) > 2:
                    out[a.asname or p[-1]] = p[2]
    return out


def _kind_constants(fn: ast.AST) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Dict):
            for k, v in zip(n.keys, n.values, strict=False):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == "kind"
                    and isinstance(v, ast.Constant)
                    and isinstance(v.value, str)
                ):
                    out.add(v.value)
        elif isinstance(n, ast.keyword) and n.arg == "kind":
            if isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
                out.add(n.value.value)
        elif (
            isinstance(n, ast.Call)
            and getattr(n.func, "attr", getattr(n.func, "id", "")) == "executor"
            and n.args
            and isinstance(n.args[0], ast.Constant)
        ):
            out.add(str(n.args[0].value))
    return out


def _asserts_fail(fn: ast.AST) -> bool:
    for n in ast.walk(fn):
        if isinstance(n, ast.Assert):
            for c in ast.walk(n):
                if isinstance(c, ast.Constant) and c.value == "FAIL":
                    return True
    return False


def _reach(fn: ast.AST, helpers: dict) -> tuple[set[str], set[str]]:
    """Names used and cell kinds named by ``fn`` and the same-file helpers it calls (transitively)."""
    used: set[str] = set()
    consts: set[str] = set()
    todo, seen = [fn], set()
    while todo:
        f = todo.pop()
        used |= {n.id for n in ast.walk(f) if isinstance(n, ast.Name)} | {
            n.attr for n in ast.walk(f) if isinstance(n, ast.Attribute)
        }
        consts |= _kind_constants(f)
        for name in used & helpers.keys() - seen:
            seen.add(name)
            todo.append(helpers[name])
    return used, consts


def covered_kinds(test_dir: Path, kind_modules: dict[str, str]) -> set[str]:
    """Kinds with a test function that runs them and asserts a FAIL verdict."""
    files = sorted(
        {p for p in test_dir.glob("test_verify*.py")}
        | {p for p in test_dir.glob("test_*executor*.py")}
    )
    found: set[str] = set()
    for path in files:
        if path.resolve() == THIS_FILE:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = _module_names(tree)
        helpers = {
            f.name: f
            for f in ast.walk(tree)
            if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not f.name.startswith("test")
        }
        for fn in ast.walk(tree):
            if not isinstance(
                fn, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) or not fn.name.startswith("test"):
                continue
            if not _asserts_fail(fn):
                continue
            used, consts = _reach(fn, helpers)
            mods = {names[u] for u in used if u in names}
            for kind, mod in kind_modules.items():
                if kind in consts or mod in mods:
                    found.add(kind)
    return found


def _kind_modules() -> dict[str, str]:
    executors._load()
    return {k: f.__module__.rsplit(".", 1)[-1] for k, f in executors._RUN.items()}


def _uncovered(test_dir: Path = UNIT) -> list[str]:
    km = _kind_modules()
    return sorted(set(km) - covered_kinds(test_dir, km))


def test_every_kind_has_negative_control_or_is_on_baseline():
    missing = sorted(set(_uncovered()) - set(BASELINE))
    assert not missing, (
        f"executor kinds without a negative control: {missing}; add a test that runs the executor and asserts a FAIL verdict"
    )


def test_baseline_kinds_that_gained_a_control_are_removed():
    km = _kind_modules()
    covered = sorted(set(BASELINE) & covered_kinds(UNIT, km))
    assert not covered, f"kinds now covered, remove from BASELINE: {covered}"


def test_baseline_is_sorted_and_names_real_kinds():
    assert sorted(set(BASELINE)) == BASELINE
    assert set(BASELINE) <= set(_kind_modules())


def test_scan_requires_run_and_fail_in_one_function(tmp_path):
    km = {"alpha": "alpha_mod", "beta": "beta_mod", "gamma": "gamma_mod"}
    (tmp_path / "test_verify_a.py").write_text(
        "from yunshu_verify.executors import alpha_mod\n"
        "def test_x():\n    out = alpha_mod.run(1, 2)\n    assert out.status == 'FAIL'\n"
        "def test_y():\n    out = beta_mod\n    assert out\n"
        "def test_z():\n    assert 'FAIL' == 'FAIL'\n    cell = {'kind': 'gamma'}\n",
        encoding="utf-8",
    )
    # beta runs but never asserts FAIL; gamma names the kind and asserts FAIL in the same function
    assert covered_kinds(tmp_path, km) == {"alpha", "gamma"}


def test_removing_the_only_control_flags_the_kind(tmp_path):
    km = {"alpha": "alpha_mod"}
    f = tmp_path / "test_verify_a.py"
    body = "from yunshu_verify.executors import alpha_mod\ndef test_x():\n    out = alpha_mod.run(1, 2)\n    assert out.status == '{v}'\n"
    f.write_text(body.format(v="FAIL"), encoding="utf-8")
    assert _uncovered_in(tmp_path, km) == []
    f.write_text(body.format(v="PASS"), encoding="utf-8")
    assert _uncovered_in(tmp_path, km) == ["alpha"]


def _uncovered_in(d: Path, km: dict[str, str]) -> list[str]:
    return sorted(set(km) - covered_kinds(d, km))


def test_new_kind_without_control_is_flagged(monkeypatch):
    monkeypatch.setitem(executors._RUN, "zz_new_kind", lambda c, x: None)
    assert "zz_new_kind" in set(_uncovered()) - set(BASELINE)


def print_uncovered() -> None:  # python tests/unit/test_verify_negctrl_ratchet.py
    print(_uncovered())


if __name__ == "__main__":
    print_uncovered()
