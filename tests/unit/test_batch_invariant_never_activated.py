"""Isolation rows A5 / A6: kernels/batch_invariant routes through the invariant kernels only while ``_STATE["active"]``.
Every family load turns it off (serving_kernels) and nothing in production turns it on; this pins that."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "python"
ON = re.compile(r"set_active\(\s*True\s*\)|_STATE\[\"active\"\]\s*=\s*True")


def test_no_production_code_activates_the_invariant_routes():
    hits = [
        str(p.relative_to(ROOT)) for p in ROOT.rglob("*.py") if ON.search(p.read_text())
    ]
    assert hits == [], hits


def test_a_verify_stack_load_turns_them_off():
    """Static, on the syntax tree, because the load itself needs a real family: ``set_active(False)`` is a call statement of
    ``_route_verify_stack`` that runs on EVERY path through it (a top-level statement of the function, not under an ``if`` / ``try``,
    not in a comment, a string or another function), and ``install`` dispatches to that route for a drafter or spec family."""
    import ast

    tree = ast.parse((ROOT / "yunshu_engine" / "serving_kernels.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_route_verify_stack")
    off = [
        n
        for n in fn.body
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and getattr(n.value.func, "id", None) == "set_active"
        and [getattr(a, "value", None) for a in n.value.args] == [False]
    ]
    assert len(off) == 1
    from yunshu_engine import serving_kernels as sk

    assert sk.ROUTES[sk.ServingPlan.VERIFY_STACK] is sk._route_verify_stack
    assert sk.serving_plan(False, True, False) is sk.ServingPlan.VERIFY_STACK
    assert sk.serving_plan(False, False, True) is sk.ServingPlan.VERIFY_STACK
