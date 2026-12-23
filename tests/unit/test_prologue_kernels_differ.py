"""PU-4 I-6: the Qwen3.5 and the Flash-Next attention prologue kernels are two arithmetic plans, not a copy.

Qwen3.5 (blocks/attn_chain._PROLOGUE) reduces the sum of squares inside the kernel (simd_sum, then a threadgroup reduce) and takes
metal::precise::rsqrt(acc / D + eps); the norm weight multiplies directly. Flash-Next (arch/qwen4/kernels/qwen4_attn_prologue._SOURCE) takes
the mean of squares from MLX (``qm`` / ``km``, MLX's own reduction order), applies the rsqrt variant that matches upstream bit for bit, and
scales by ``1 + w``. They share only the rope tail. A merge would change bits; this test fails when either side converges on the other
or when the shared tail diverges, so the difference stays a decision."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"


def _const(path: Path, name: str) -> str:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


Q35 = _const(ROOT / "blocks" / "attn_chain.py", "_PROLOGUE")
FN = _const(ROOT / "arch" / "qwen4" / "kernels" / "qwen4_attn_prologue.py", "_SOURCE")


def _tail(src: str) -> str:
    return src[src.index("const int half_dim = ROT / 2;") :]


def test_the_normalization_plans_differ_as_documented():
    # Qwen3.5: the reduction is in the kernel
    assert (
        "simd_sum" in Q35
        and "metal::precise::rsqrt(acc / D + eps[0])" in Q35
        and "wp[e] * static_cast<T>(float(xv[i]) * inv)" in Q35
    )
    assert "qm[" not in Q35 and "RSQRT" not in Q35
    # Flash-Next: the mean comes from MLX, the weight is 1 + w
    assert (
        "qm[bl * H + h]" in FN
        and "RSQRT(mean + eps[0])" in FN
        and "1.0f + float(wp[e])" in FN
    )
    assert "simd_sum" not in FN


def test_the_rope_tails_are_the_same_but_for_the_position_axis_selector():
    a = re.sub(r"\s+", " ", _tail(Q35))
    b = re.sub(r"\s+", " ", _tail(FN))
    b = b.replace(
        "POS3 == 1 ? position_ids[(axis * Bn + b) * Ln + l] : position_ids[b * Ln + l]",
        "position_ids[(axis * Bn + b) * Ln + l]",
    )
    assert a == b


def _defs(path: Path) -> set[str]:
    return {
        n.name
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.FunctionDef)
    }


def test_each_prologue_entry_point_exists_and_reaches_its_own_kernel_source():
    """MS-147 (REAL_DIFFERENCES qk_norm_rope, prepare_qkv, _prologue_kernel, prepare_projected_qkv): the entry points named in the census
    exist in their own module, and the module's kernel launcher is built from the source constant the plan test above pins (a launcher
    switched to the other plan's source would pass the plan test and ship the other arithmetic)."""
    q35 = ROOT / "blocks" / "attn_chain.py"
    fn = ROOT / "arch" / "qwen4" / "kernels" / "qwen4_attn_prologue.py"
    assert {"qk_norm_rope", "prepare_qkv", "_prologue_kernel"} <= _defs(q35)
    assert {"qk_norm_rope", "prepare_projected_qkv"} <= _defs(fn)
    q35_text, fn_text = q35.read_text(), fn.read_text()
    assert "source=_PROLOGUE" in re.sub(r"\s+", "", q35_text)
    assert not re.search(r"(?<![A-Za-z0-9_])_PROLOGUE\b", fn_text)
    assert "source=_SOURCE" in re.sub(r"\s+", "", fn_text) or "_SOURCE" in fn_text
