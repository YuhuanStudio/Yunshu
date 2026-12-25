"""L-B-4 (PU-5): three DFlash classes, three roles.

``DFlashBatch`` is a decode set (``DecodeSet``): it owns the Qwen3.5 rows' window contract, the lane tree verify and the step loop. ``FlashNextDFlash``
is that class specialised for Flash-Next (a subclass: chain windows through ``flashnext.chain_forward`` instead of the lane tree verify; it overrides
only the window commit / abort, join, step and chain construction). ``round_driver.dflash_row.DFlashDrafter`` is a block *drafter* of the generic layer
(an ``NgramDrafter`` proposing into the generic layer's own window loop; it has no verify and no step). Pinned by class relations and method sets."""

import ast
from pathlib import Path

PY = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"


def _cls(rel: str, name: str) -> ast.ClassDef:
    for n in ast.walk(ast.parse((PY / rel).read_text())):
        if isinstance(n, ast.ClassDef) and n.name == name:
            return n
    raise AssertionError(name)


def _methods(c: ast.ClassDef) -> set[str]:
    return {m.name for m in c.body if isinstance(m, ast.FunctionDef)}


def test_the_class_relations():
    assert [
        ast.unparse(b) for b in _cls("arch/qwen35/dflash.py", "DFlashBatch").bases
    ] == ["DecodeSet"]
    assert [
        ast.unparse(b)
        for b in _cls("arch/qwen4/flashnext_dflash.py", "FlashNextDFlash").bases
    ] == ["DFlashBatch"]
    assert [
        ast.unparse(b)
        for b in _cls("round_driver/dflash_row.py", "DFlashDrafter").bases
    ] == ["NgramDrafter"]


def test_flash_next_overrides_only_what_differs():
    over = _methods(_cls("arch/qwen4/flashnext_dflash.py", "FlashNextDFlash"))
    base = _methods(_cls("arch/qwen35/dflash.py", "DFlashBatch"))
    assert (
        over - base
        == {
            "positions",
            # one answer per row per round for the forced window and the copy proposal
            "_forced",
            "_copied",
            "_chain",
            "_queue_next",
            # the plain-or-lane mode and the drafter ring's deferred catch-up (a plain step drafts nothing)
            "wants_plain",
            "_left_plain",
            "cap",
            "depth",
            "_file_period",
            "_calibrate",  # profile runs: the drafter's sureness against what was accepted (SPEC-42)
            "forward",
            "drop_open",
            "_defer_head",
            "sync_head",
            "_defer_ring",
            "_flush_ring",
        }
    )  # new in Flash-Next
    assert over & base == {
        "_abort_window",
        "_commit_window",
        "__init__",
        "join",
        "take",
        "_open_copy_rows",
        "leave",
        "step",
        "_step_rows",
    }
    step = ast.unparse(_cls("arch/qwen4/flashnext_dflash.py", "FlashNextDFlash"))
    assert "chain_forward" in step and "tree_forward" not in step
    assert "tree_forward" in ast.unparse(
        _cls("arch/qwen35/dflash.py", "DFlashBatch")
    ) or "forward(" in ast.unparse(_cls("arch/qwen35/dflash.py", "DFlashBatch"))


def test_the_generic_dflash_drafter_is_a_proposer_without_a_verify_or_a_step():
    ms = _methods(_cls("round_driver/dflash_row.py", "DFlashDrafter"))
    assert ms == {"__init__", "absorb", "_propose"}
    assert not ms & {"step", "commit_window", "begin_window", "join"}
