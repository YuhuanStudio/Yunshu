"""L-B-6 (PU-10): the Flash-Next verify has ONE dispatch point (``flashnext.chain_forward``); the other entries are the bit plans it selects.

``_row_verify`` (a row on its own cache through the upstream verifier: media / unfused DFlash), ``native_chain_forward`` (the upstream layer loop with
shared dense projections) and the fused-kernel loop are three arithmetic plans, not three copies. ``arch.qwen35.packed_verify.forward`` is the Qwen3.5
packed window forward (tree / chain over Slots) and is never reached from Flash-Next. This pins who calls whom, so a new caller that bypasses the
dispatch point (choosing a plan elsewhere) or a Flash-Next path into the Qwen3.5 forward fails."""

import ast
from pathlib import Path

PY = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"


def _calls(name: str) -> dict[str, set[str]]:
    """file -> enclosing function names that call ``name`` (a bare name or an attribute with that name)."""
    out: dict[str, set[str]] = {}
    for p in PY.rglob("*.py"):
        tree = ast.parse(p.read_text())
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            for c in ast.walk(fn):
                if isinstance(c, ast.Call):
                    f = c.func
                    got = (
                        f.id
                        if isinstance(f, ast.Name)
                        else f.attr
                        if isinstance(f, ast.Attribute)
                        else None
                    )
                    if got == name:
                        out.setdefault(p.relative_to(PY).as_posix(), set()).add(fn.name)
    return out


def test_the_flash_next_bit_plans_are_reached_only_through_chain_forward():
    row = _calls("_row_verify")["arch/qwen4/flashnext.py"] - {"_row_verify"}
    assert row <= {"chain_forward", "fused_chain_forward"}, row
    native = _calls("native_chain_forward")
    assert set(native) <= {"arch/qwen4/flashnext.py", "arch/qwen4/native_chain.py"}
    assert native.get("arch/qwen4/flashnext.py") == {"chain_forward"}


def test_the_dispatch_point_names_every_plan():
    src = ast.unparse(
        next(
            n
            for n in ast.walk(ast.parse((PY / "arch/qwen4/flashnext.py").read_text()))
            if isinstance(n, ast.FunctionDef) and n.name == "chain_forward"
        )
    )
    for plan in ("fused_chain_forward", "_row_verify", "native_chain_forward"):
        assert plan in src, plan


def test_the_qwen35_packed_window_forward_is_never_reached_from_flash_next():
    callers = _calls("forward")
    qwen4 = [f for f in callers if f.startswith("arch/qwen4/")]
    # forward() of arch.qwen35.packed_verify is imported by the Qwen3.5 DFlash batch; no arch/qwen4 module calls it by that import
    assert "arch/qwen35/dflash.py" in callers
    src = "".join((PY / f).read_text() for f in qwen4)
    assert (
        "qwen35.packed_verify import" not in src
        or "native_chain_forward" in src.split("qwen35.packed_verify import")[1][:80]
    )
