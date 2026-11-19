"""Flash-Next selects its experts inside the kernel; the Qwen3.5 verify gather takes precomputed indices."""

from pathlib import Path

PY = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine" / "arch"
FN = PY / "qwen4/kernels/tf_flash_next/experts.py"
GATHERS = [PY / "qwen35/kernels/omlx/moe_verify_gather.py"]  # omlx_q4 is a stub over it


def test_flash_next_picks_experts_in_kernel():
    assert FN.read_text().count("simd_topk") >= 2


def test_qwen35_gather_reads_given_indices_and_never_picks():
    for path in GATHERS:
        text = path.read_text()
        assert "simd_topk" not in text, path
        assert (
            '"rhs"' in text
            and "def fused_switch(switch_mlp, x: mx.array, indices" in text
        ), path
