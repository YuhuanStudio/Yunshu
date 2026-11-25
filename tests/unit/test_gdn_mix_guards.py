"""L-B-8: the thresholds in the served fused-kernel installs (``blocks/gdn_split.py``, kernels in ``kernels/gdn_prefill.py``) are the certified domain of the fused kernels, and ``dflash_plan.reorder``'s width-1 return is a launch-avoiding identity.

The fused conv + SiLU (rows >= 3: it rewrites the 3-row conv window from the last 3 rows) and the fused q/k RMS scale (head dim 128) were certified
bit-equal to MLX's own concat + conv1d + silu and to ``_normalize_qk`` by tests/unit/test_gdn_conv_fused.py and test_coldfuse_norm_scale.py over the
row counts listed in their parametrize decorators. A threshold that moves outside the certified list (S >= 2, a 64-wide head) fails here until the
certification covers it; ``reorder`` width 1 is certified with the general kernel by test_gdn_tree_order (widths 1..8)."""

import ast
import contextlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFILL = ROOT / "python/yunshu_engine/kernels/gdn_prefill.py"
SPLIT = ROOT / "python/yunshu_engine/blocks/gdn_split.py"


def _served_source(name: str, path: Path = PREFILL) -> str:
    fn = next(
        n
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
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


def _module_constants(path) -> dict:
    """Module-level literal assignments by value (formatting of the source does not matter)."""
    out = {}
    for node in ast.parse(path.read_text()).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            with contextlib.suppress(ValueError):
                out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def test_the_fused_conv_threshold_is_the_certified_minimum():
    eligible = _served_source("conv_eligible", SPLIT)
    body = _served_source("SplitPrefillGDN", SPLIT)
    assert (
        "S >= CONV_MIN_ROWS" in eligible
        and "self.conv_kernel_size == CONV_KERNEL" in eligible
        and "inputs.dtype == mx.bfloat16" in eligible
        and "update_window(0, mixed_qkv[:, S - 3:], 3)" in body
    )
    consts = _module_constants(SPLIT)
    assert consts["CONV_MIN_ROWS"] == 3 and consts["CONV_KERNEL"] == 4
    rows = _parametrized("test_gdn_conv_fused.py", "rows")
    assert min(rows) == 3 and {3, 4, 5, 64, 2048} <= set(rows)


def test_the_fused_norm_guard_is_the_certified_head_dim():
    src = _served_source("normalize_qk", SPLIT)
    assert "q.shape[-1] == k.shape[-1] == NORM_HEAD_DIM" in src
    assert _module_constants(SPLIT)["NORM_HEAD_DIM"] == 128
    tokens = _parametrized("test_coldfuse_norm_scale.py", "tokens")
    assert {1, 128, 2048} <= set(tokens)


def test_the_owned_body_routes_to_the_fused_kernels():
    # the fused kernels are called from the block under the certified envelope; outside it the call is the model's own forward
    body = _served_source("SplitPrefillGDN", SPLIT)
    assert "gdn_prefill.fused_conv_silu(state, mixed_qkv, self.conv1d.weight)" in body
    assert "return super().__call__(inputs, mask=mask, cache=cache, **kwargs)" in body
    norm = _served_source("normalize_qk", SPLIT)
    assert (
        "fused_norm_scale(q, inverse=True)" in norm
        and "fused_norm_scale(k, inverse=False)" in norm
    )
    assert "return self._normalize_qk(q, k)" in norm
    for name in ("fused_conv_silu", "fused_norm_scale"):
        assert "mx.fast.metal_kernel(" in _served_source(name), name


def test_reorder_width_one_is_a_launch_avoiding_identity(monkeypatch):
    import mlx.core as mx

    from yunshu_engine.arch.qwen35 import dflash_plan

    def no_launch(*a, **k):
        raise AssertionError("width 1 must not launch the order kernel")

    monkeypatch.setattr(dflash_plan, "_ORDER_KERNEL", no_launch)
    tokens, parents = mx.array([7], dtype=mx.int32), mx.array([-1], dtype=mx.int32)
    new_tokens, new_parents, perm = dflash_plan.reorder(tokens, parents)
    assert new_tokens.tolist() == [7] and new_parents.tolist() == [-1]
    assert perm.tolist() == [0]
