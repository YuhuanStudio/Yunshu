"""L-B-8: the thresholds in the served fused-kernel installs (``kernels/gdn_prefill.py``) are the certified domain of the fused kernels, and ``dflash_plan.reorder``'s width-1 return is a launch-avoiding identity.

The fused conv + SiLU (rows >= 3: it rewrites the 3-row conv window from the last 3 rows) and the fused q/k RMS scale (head dim 128) were certified
bit-equal to MLX's own concat + conv1d + silu and to ``_normalize_qk`` by tests/unit/test_gdn_conv_fused.py and test_coldfuse_norm_scale.py over the
row counts listed in their parametrize decorators. A threshold that moves outside the certified list (S >= 2, a 64-wide head) fails here until the
certification covers it; ``reorder`` width 1 is certified with the general kernel by test_gdn_tree_order (widths 1..8)."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFILL = ROOT / "python/yunshu_engine/kernels/gdn_prefill.py"


def _served_source(name: str) -> str:
    fn = next(
        n
        for n in ast.walk(ast.parse(PREFILL.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    return ast.unparse(fn)


def _parametrized(test_file: str, arg: str) -> list[int]:
    tree = ast.parse((ROOT / "tests/unit" / test_file).read_text())
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for dec in fn.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and ast.unparse(dec.func).endswith("parametrize")
                    and dec.args
                    and ast.literal_eval(dec.args[0]) == arg
                ):
                    return list(ast.literal_eval(dec.args[1]))
    raise AssertionError(f"{arg} not parametrized in {test_file}")


def test_the_fused_conv_threshold_is_the_certified_minimum():
    src = _served_source("install_fused_conv")
    assert (
        "S >= 3" in src
        and "self.conv_kernel_size == 4" in src
        and "inputs.dtype == mx.bfloat16" in src
        and "update_window(0, mixed_qkv[:, S - 3:], 3)" in src
    )
    rows = _parametrized("test_gdn_conv_fused.py", "rows")
    assert min(rows) == 3 and {3, 4, 5, 64, 2048} <= set(rows)


def test_the_fused_norm_guard_is_the_certified_head_dim():
    src = _served_source("install_norm_scale")
    assert "q.shape[-1] == k.shape[-1] == 128" in src
    tokens = _parametrized("test_coldfuse_norm_scale.py", "tokens")
    assert {1, 128, 2048} <= set(tokens)


def test_the_served_installs_route_to_the_fused_kernels():
    # the fused kernels are real differences from the stock op: the served installs call them under the gates
    # and fall back to the stock __call__ / _normalize_qk outside them; a converged install fails here
    conv = _served_source("install_fused_conv")
    assert "fused_conv_silu(state, mixed_qkv, self.conv1d.weight)" in conv
    assert "return original(self, inputs, mask=mask, cache=cache, **kwargs)" in conv
    norm = _served_source("install_norm_scale")
    assert (
        "fused_norm_scale(q, inverse=True), fused_norm_scale(k, inverse=False)" in norm
    )
    assert "return original(self, q, k)" in norm
    for name in ("fused_conv_silu", "fused_norm_scale"):
        assert "mx.fast.metal_kernel(" in _served_source(name), name


def test_reorder_width_one_is_certified_with_the_general_kernel():
    src = (ROOT / "python/yunshu_engine/arch/qwen35/dflash_plan.py").read_text()
    fn = next(
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and n.name == "reorder"
    )
    assert "width == 1" in ast.unparse(fn)
    order = (ROOT / "tests/unit/test_gdn_tree_order.py").read_text()
    assert "for width in range(1, 9)" in order
