"""L-B-7 (PU-2): the two ``apply_qwen35_gdn_prework_patch`` are two vendored oMLX snapshots, each now family-specific.

``kernels/omlx`` is the Qwen3.5 snapshot (the project's ``gdn_qk_eps``; its Qwen4 half is deleted), ``kernels/omlx_q4`` the one the Flash-Next GDN layer
runs on (fixed constants, Qwen4 prefill / decode / verify plans, 16-row verify windows; its Qwen3.5 decode half is deleted). This pins the divergence
markers and a size floor, and both stay registered in vendor.json."""

import difflib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
K = ROOT / "python/yunshu_engine/kernels"
A = (K / "omlx/gdn_prework.py").read_text()
B = (K / "omlx_q4/gdn_prework.py").read_text()


def test_the_two_trees_diverge_in_the_documented_ways():
    # neither tree reads an env switch: the fused Flash-Next GDN routes are always on (settings registry rule)
    assert "OMLX_QWEN4" not in A and "OMLX_QWEN4" not in B
    assert (
        "from yunshu_engine.kernels import gdn_msl, gdn_qk_eps" in A
        and "import gdn_qk_eps" not in B
    )
    assert "import normalize_qk" not in A and "import normalize_qk" not in B
    assert "_QWEN4_VERIFY_MAX_ROWS = 16" in B
    assert "_QWEN4_PREFILL_ENABLED = True" in B


def test_the_trees_are_not_near_copies():
    a = [l for l in A.replace("omlx_q4", "omlx").splitlines()]
    b = [l for l in B.replace("omlx_q4", "omlx").splitlines()]
    changed = sum(
        1
        for tag, *_ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
        if tag != "equal"
    )
    differing = sum(
        max(i2 - i1, j2 - j1)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, a, b, autojunk=False
        ).get_opcodes()
        if tag != "equal"
    )
    assert changed >= 10 and differing >= 300, (changed, differing)


def test_both_trees_are_registered_upstream_tracked_code():
    text = (ROOT / "vendor.json").read_text()
    assert "kernels/omlx" in text and "omlx_q4" in text
    json.loads(text)


def _kernel_source_expr(text: str) -> str:
    import ast

    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == "_kernel":
            for call in ast.walk(node):
                if isinstance(call, ast.keyword) and call.arg == "source":
                    return ast.unparse(call.value)
    raise AssertionError("no source= in _kernel")


def test_the_fused_prework_launchers_dispatch_different_kernel_sources():
    assert "gdn_qk_eps.render" in _kernel_source_expr(A)
    assert _kernel_source_expr(B) == "_SOURCE"


def _function_names_called(text: str, fn: str) -> set[str]:
    import ast

    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == fn:
            return {
                c.func.id
                for c in ast.walk(node)
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
            }
    raise AssertionError(f"def {fn} not found")


def test_gdn_prework_fused_is_one_launcher_per_tree_and_each_builds_its_own_kernel():
    """MS-147 (REAL_DIFFERENCES gdn_prework_fused, omlx and omlx_q4): each tree defines its own ``gdn_prework_fused`` launcher and the
    launcher reaches the tree's own ``_kernel`` (the kernel whose source expression the test above pins as different)."""
    for text in (A, B):
        assert text.count("def gdn_prework_fused(") == 1
        assert "_kernel" in _function_names_called(text, "gdn_prework_fused")
    assert _kernel_source_expr(A) != _kernel_source_expr(B)
