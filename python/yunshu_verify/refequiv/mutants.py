"""Known-bad candidates for the refactor equivalence cell: a copy of a tree with one deliberate no-op added per projection call.

``noop_kernel`` adds ``x = x + 0`` (one extra elementwise Metal kernel per call, numerically identical) and ``py_call`` adds one
extra Python function call, both at the start of the Qwen3.5 verify projection (``patched_call`` of qwen35_verify_qmm.py), which every
decode round runs once per layer projection. The cell must report the first as a dispatch-trace FAIL and the second as a
call-count difference. ``make_mutant(tree, dest, kind)`` copies ``python/`` of a tree and edits the copy.
"""

from __future__ import annotations

import shutil
from pathlib import Path

REL = "python/yunshu_engine/arch/qwen35/kernels/omlx/qwen35_verify_qmm.py"
ANCHOR = "    def patched_call(self, x):\n"
EDITS = {
    "noop_kernel": ANCHOR
    + "        x = x + 0  # MUTANT: one extra elementwise kernel\n",
    "py_call": ANCHOR + "        _mutant_noop()  # MUTANT: one extra python call\n",
}
PY_CALL_DEF = "\n\ndef _mutant_noop():\n    return None\n"


def apply(source: str, kind: str) -> str:
    """The mutated file text; raises when the anchor is not found exactly once (the engine moved: update the mutant)."""
    if kind not in EDITS:
        raise ValueError(f"unknown mutant {kind!r}; known: {sorted(EDITS)}")
    if source.count(ANCHOR) != 1:
        raise ValueError(f"mutant anchor found {source.count(ANCHOR)} times in {REL}")
    out = source.replace(ANCHOR, EDITS[kind])
    return out + PY_CALL_DEF if kind == "py_call" else out


def make_mutant(tree: str | Path, dest: str | Path, kind: str) -> Path:
    """Copy ``<tree>/python`` to ``<dest>/python`` and apply the mutant there (the tree itself is never touched)."""
    tree, dest = Path(tree), Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(
        tree / "python",
        dest / "python",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    f = dest / REL
    f.write_text(apply(f.read_text(), kind))
    return dest
