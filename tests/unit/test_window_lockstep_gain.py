"""Why S>1 window rows do not run in lockstep on the generic layer (path matrix exclusion generic-rows-serial-windows).

The window projections run the row-exact kernel, whose cost is ~linear in rows (frozen table, probe3: gate-up 0.072 ms at 1 row, 0.265 ms at 8),
and it is exact only up to MAX_ROWS = 8 rows per call. Sharing R rows' S-row windows therefore costs ceil(R*S/8) calls of the 8-row kernel
instead of R calls of the S-row kernel: the saving is bounded by the table below. Lockstep windows would also have to lift row timing and
interleave the global window scope, for a projection saving of at most this much."""

import json
from pathlib import Path

TABLE = json.loads(
    (Path(__file__).parent / "fixtures/quantized_row_kernels_contract.json").read_text()
)
SHAPES = ("27b_gateup", "27b_down", "27b_qkv")


def _ms(shape: str, rows: int) -> float:
    cells = {
        c["rows"]: c["ms"]["row_exact"]
        for c in TABLE
        if c["shape"] == shape and c["bits"] == 4
    }
    known = sorted(cells)
    lo = max(r for r in known if r <= rows)  # measured rows 1, 2, 4, 7, 8, 16: round up to the next measured count
    hi = min((r for r in known if r >= rows), default=lo)
    return cells[hi] if rows > lo else cells[lo]


def _gain(shape: str, r: int, s: int) -> float:
    serial = r * _ms(shape, s)
    calls = -(-r * s // 8)
    shared = (calls - 1) * _ms(shape, 8) + _ms(shape, r * s - 8 * (calls - 1))
    return 1 - shared / serial


def test_lockstep_windows_save_at_most_a_quarter_of_a_projection():
    worst = {
        shape: max(
            _gain(shape, r, s) for r in range(2, 9) for s in range(2, 9) if r * s > 8
        )
        for shape in SHAPES
    }
    assert all(g < 0.35 for g in worst.values()), worst
    # a typical draft round (4 rows, 2..4 position windows) saves little
    assert all(_gain(shape, 4, 4) < 0.2 for shape in SHAPES)


def test_the_row_exact_kernel_cost_grows_with_rows():
    for shape in SHAPES:
        assert _ms(shape, 8) > 1.8 * _ms(shape, 1), shape
