"""Three few-row quantized matmuls, three contracts (measured with scripts/research/quantized_row_kernels_probe.py on M5):

- row_exact_qmv: each row equals the stock one-row matmul bit for bit (decode and verify rows; the spec-on == spec-off anchor).
- lane_qmm (grouped_linears / lane_head): row-invariant, NOT equal to the stock one-row bits, the fastest from 4 rows on.
- sg8 (invariant_linear): row-invariant, NOT equal to stock or to lane; the non-NAX fallback of the lane kernel (slower than lane).
Different bits, so none can replace another without an arithmetic change; the frozen table pins the measured reasons.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = json.loads(
    (Path(__file__).parent / "fixtures/quantized_row_kernels_contract.json").read_text()
)
PY = ROOT / "python/yunshu_engine"


def _cells(shape_prefix: str = "27b"):
    return [c for c in TABLE if c["shape"].startswith(shape_prefix)]


def test_row_exact_equals_stock_and_is_row_invariant_everywhere():
    assert all(
        c["equals_stock"]["row_exact"] and c["row_invariant"]["row_exact"]
        for c in TABLE
    )


def test_lane_and_sg8_are_row_invariant_and_differ_from_stock_bits():
    shapes = {c["shape"] for c in _cells() if c["bits"] == 4}
    assert shapes
    for shape in shapes:
        cells = [c for c in _cells() if c["shape"] == shape]
        assert all(c["row_invariant"]["lane"] for c in cells)
        assert any(not c["equals_stock"]["lane"] for c in cells), shape
        sg8 = [c for c in cells if c["equals_stock"].get("sg8") is not None]
        assert all(c["row_invariant"]["sg8"] for c in sg8)
        assert any(not c["equals_stock"]["sg8"] for c in sg8), shape


def test_sg8_and_lane_never_agree_so_neither_replaces_the_other():
    assert not any(c["pairwise"].get("sg8=lane") for c in TABLE)


def test_lane_is_faster_than_sg8_and_row_exact_from_four_rows():
    for c in _cells("27b_gateup") + _cells("27b_down"):
        if c["rows"] >= 4 and c["bits"] == 4:
            assert c["ms"]["lane"] < c["ms"]["row_exact"], c
            if c["ms"]["sg8"] is not None:
                assert c["ms"]["lane"] < c["ms"]["sg8"], c


def _source(rel: str, name: str) -> str:
    text = (PY / rel).read_text()
    m = re.search(rf"^def {name}\(.*?(?=^def |\Z)", text, re.S | re.M)
    assert m, name
    return m.group(0)


def test_each_route_calls_its_own_kernel_only():
    inv = _source("kernels/batch_invariant.py", "invariant_linear")
    assert "vk_qmm_sg8" in inv and "lane_qmm" not in inv and "row_exact" not in inv
    grouped = (PY / "kernels/lane_virtual.py").read_text()
    assert "lane_qmm" in grouped and "vk_qmm_sg8" not in grouped
    row = _source("blocks/linear.py", "row_exact")
    assert (
        "get_quantized_linear" in row
        and "vk_qmm_sg8" not in row
        and "lane_matmul" not in row
    )
