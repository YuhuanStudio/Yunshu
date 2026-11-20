"""PU-4 I-2: tree_verify's two int8 wrappers (_tile_partials_q8, _tree_attention_fused_q8) were pure forwarders to the installed kernel hooks;
the call sites now call the hooks directly after require_int8_kernels(). The argument lists are frozen from main (AST hashes)."""

import ast
import hashlib
from pathlib import Path

SRC = (
    Path(__file__).resolve().parents[2]
    / "python/yunshu_engine/arch/qwen35/tree_verify.py"
)
FROZEN = {
    "TILE_PARTIALS_Q8": "1e99ca006d0d79d1",
    "TREE_ATTENTION_FUSED_Q8": "c203105b91732eda",
}


def _calls(tree):
    out = {}
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in FROZEN
        ):
            out[n.func.id] = hashlib.sha256(
                ast.dump(ast.List(elts=n.args, ctx=ast.Load())).encode()
            ).hexdigest()[:16]
    return out


def test_hook_call_arguments_are_the_old_wrappers_arguments():
    assert _calls(ast.parse(SRC.read_text())) == FROZEN


def test_the_wrappers_are_gone_and_the_guard_stays():
    src = SRC.read_text()
    assert (
        "def _tile_partials_q8" not in src and "def _tree_attention_fused_q8" not in src
    )
    assert "require_int8_kernels()" in src.split("def tree_attention(")[1]
