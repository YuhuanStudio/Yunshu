"""PU-4 I-1: the int8 verify oracles moved out of production code with their bodies unchanged (AST hashes taken from main before the move)."""

import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FROZEN = {
    "tile_partials_q8_reference": "d9d4d9a80204155c",
    "tree_attention_fused_q8_reference": "65e7364a9712d831",
    "tree_attention_int8_reference": "42a3598fc1954872",
}


def test_oracle_bodies_are_the_frozen_ones():
    tree = ast.parse((ROOT / "tests/support/int8_oracles.py").read_text())
    got = {
        n.name: hashlib.sha256(ast.dump(n).encode()).hexdigest()[:16]
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
    }
    assert got == FROZEN


def test_production_tree_verify_has_no_reference_functions():
    src = (ROOT / "python/yunshu_engine/arch/qwen35/tree_verify.py").read_text()
    assert not any(f"def {n}" in src for n in FROZEN)
