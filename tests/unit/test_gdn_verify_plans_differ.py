"""Flash-Next's verify GDN (fused _qwen4_verify plan) and Qwen3.5's window GDN (gdn_replay.window) are different plans."""

import ast
from pathlib import Path

PY = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
Q4 = PY / "arch/qwen4/kernels/qwen4_gdn.py"
TV = PY / "arch/qwen35/tree_verify.py"


def _func_src(path: Path, name: str) -> str:
    text = path.read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node) or ""
    raise AssertionError(f"{name} missing in {path}")


def test_flash_next_runs_the_fused_qwen4_verify_plan_not_the_replay():
    one, rows = _func_src(Q4, "gated_delta"), _func_src(Q4, "gated_delta_rows")
    assert "_qwen4_verify(" in one and "_qwen4_verify_step(" in rows
    assert "gdn_replay" not in Q4.read_text()


def test_qwen35_window_runs_gdn_replay_window_not_the_fused_plan():
    src = _func_src(TV, "_gdn_layer")
    assert "gdn_replay.window(" in src
    assert "_qwen4_verify" not in src
