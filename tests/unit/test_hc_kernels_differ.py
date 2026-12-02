"""MODM audit B21: the two hyper-connection implementations are different mechanisms, not duplicates, and the census pins that.

``kernels/hc_rows.py::RowInvariantHyperConnection`` is a Python composition: a decode window of 2..8 positions runs the one-token decode
path's own per-position collapse / norm / expand calls (DeepSeek-V4, GLM-5.3), with no Metal source of its own. ``arch/qwen4/kernels/
tf_flash_next/hc.py::hc_norm`` is Flash-Next's fused Metal kernel family (write the branch back into the streams, sum the squares for the
next norm in one launch). One cannot replace the other: the first exists because upstream's fused window kernel rounds differently from
the decode path, the second IS a fused kernel with its own rounding."""

from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"


def test_the_row_invariant_hc_has_no_kernel_of_its_own_and_the_flash_next_hc_is_a_kernel():
    rows = (ENGINE / "kernels" / "hc_rows.py").read_text()
    fused = (
        ENGINE / "arch" / "qwen4" / "kernels" / "tf_flash_next" / "hc.py"
    ).read_text()
    assert "metal_kernel" not in rows and "RowInvariantHyperConnection" in rows
    assert "def hc_norm" in fused and ("kernel(" in fused or "metal_kernel" in fused)
