"""L-B-7 (PU-2): the two ``apply_qwen35_gdn_prework_patch`` are two vendored oMLX snapshots, not one function twice.

``kernels/omlx`` is the Qwen3.5 snapshot (feature toggles read from OMLX_* environment variables, the project's ``gdn_qk_eps``), ``kernels/omlx_q4`` the
one the Flash-Next GDN layer runs on (fixed constants, mlx-lm's ``normalize_qk`` eps, Qwen4 prefill / decode / verify plans, 16-row verify windows).
They differ in about 470 lines; this pins the divergence markers and a size floor so a convergence (one tree rebased onto the other) shows up as a
failed test that asks for the merge, and both stay registered in vendor.json."""

import difflib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
K = ROOT / "python/yunshu_engine/arch/qwen35/kernels"
A = (K / "omlx/qwen35_gdn_prework.py").read_text()
B = (K / "omlx_q4/qwen35_gdn_prework.py").read_text()


def test_the_two_trees_diverge_in_the_documented_ways():
    assert (
        'os.environ.get("OMLX_QWEN4_GDN_PREFILL_FUSED"' in A
        and "OMLX_QWEN4" not in B.replace("OMLX_QWEN4 ", "")
    )
    assert (
        "from yunshu_engine.kernels import gdn_qk_eps" in A
        and "import gdn_qk_eps" not in B
    )
    assert (
        "from mlx_lm.models.gated_delta import normalize_qk" in B
        and "import normalize_qk" not in A
    )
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
    assert "arch/qwen35/kernels/omlx" in text and "omlx_q4" in text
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
