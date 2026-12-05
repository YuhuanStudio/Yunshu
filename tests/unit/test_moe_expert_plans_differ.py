"""Flash-Next selects its experts inside the kernel; the Qwen3.5 verify gather takes precomputed indices."""

from pathlib import Path

PY = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine" / "arch"
FN = PY / "qwen4/kernels/tf_flash_next/experts.py"
GATHERS = [PY.parent / "kernels/omlx/moe_verify_gather.py"]  # omlx_q4 is a stub over it


def test_flash_next_picks_experts_in_kernel():
    assert FN.read_text().count("simd_topk") >= 2


def test_qwen35_gather_reads_given_indices_and_never_picks():
    for path in GATHERS:
        text = path.read_text()
        assert "simd_topk" not in text, path
        # deleted: no caller; the verify experts are gather_qmv's callers only
        assert "def fused_switch" not in text, path
        assert '"rhs"' in text and "def gather_qmv(linear, x: mx.array, rhs" in text, (
            path
        )


def _fn_source(name: str) -> str:
    import ast

    text = FN.read_text()
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node) or ""
    raise AssertionError(f"def {name} not found in {FN}")


def test_router_expert_gateup_and_expert_down_y_exist_and_stay_off_the_gather_path():
    """MS-147 (REAL_DIFFERENCES router, expert_gateup, expert_down_y): the three Flash-Next expert launchers exist, none of them
    imports the Qwen3.5 verify gather, and the pick of the experts is in the kernels they launch (the test above), not in a host
    index array they read."""
    for name in ("router", "expert_gateup", "expert_down_y"):
        body = _fn_source(name)
        assert body.startswith("def "), name
        assert "gather_qmv" not in body and "moe_verify_gather" not in body, name
    assert "moe_verify_gather" not in FN.read_text()
