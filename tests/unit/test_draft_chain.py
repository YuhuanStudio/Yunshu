"""blocks/draft_chain.py: the greedy draft chain both native MTP heads share (rows with depth 0, a given first token, steps)."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.blocks.draft_chain import draft_chain  # noqa: E402


def _rows(n):
    return [SimpleNamespace(i=i) for i in range(n)]


def test_chain_reads_first_token_then_steps_and_cuts_per_row_depth():
    rows = _rows(3)
    heads = mx.arange(3, dtype=mx.int32)[:, None] * 10  # state = 10 * row
    calls = []

    def readout(hid, live):
        calls.append(("readout", [r.i for r in live]))
        return hid[:, 0] + 1

    def step(j, live, hid, tok):
        calls.append(("step", j, [r.i for r in live]))
        return hid + 100, tok + 1

    out = draft_chain(rows, heads, [3, 0, 2], None, readout, step)
    assert [o.tolist() for o in out] == [[1, 2, 3], [], [21, 22]]
    assert calls == [("readout", [0, 2]), ("step", 1, [0, 2]), ("step", 2, [0, 2])]


def test_given_first_token_skips_the_readout_and_depth_one_never_steps():
    rows = _rows(2)
    heads = mx.zeros((2, 4))
    first = mx.array([7, 9], dtype=mx.int32)

    def boom(*_):
        raise AssertionError("not called")

    out = draft_chain(rows, heads, [1, 1], first, boom, boom)
    assert [o.tolist() for o in out] == [[7], [9]]


def test_no_live_rows_gives_empty_arrays():
    out = draft_chain(_rows(2), mx.zeros((2, 1)), [0, 0], None, None, None)
    assert [o.shape for o in out] == [(0,), (0,)]
