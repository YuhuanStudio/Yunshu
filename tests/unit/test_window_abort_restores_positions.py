"""CPU: a decode set's ``_abort_window`` leaves the row's caches at ``row.n``, or marks a row that cannot go back (B-442)."""

from types import SimpleNamespace

from yunshu_engine.round_driver.dense import DenseBatch
from yunshu_engine.round_driver.generic import GenericBatch


class Plain:
    def __init__(self, offset):
        self.offset = offset

    def is_trimmable(self):
        return True

    def trim(self, n):
        self.offset -= n


class Recurrent:
    """An ``ArraysCache``: no positions to count and nothing to trim."""


def test_a_plain_cache_is_trimmed_back_to_the_rows_length():
    caches = [Plain(13), Plain(11), Plain(10)]  # appended by some layers only
    row = SimpleNamespace(n=10, cache=caches, broken=False)
    GenericBatch._abort_window(SimpleNamespace(), row, (3, None))
    assert [c.offset for c in caches] == [10, 10, 10] and not row.broken


def test_a_recurrent_state_outside_a_transaction_marks_the_row_broken():
    row = SimpleNamespace(n=10, cache=[Plain(11), Recurrent()], broken=False)
    GenericBatch._abort_window(SimpleNamespace(), row, (1, None))
    assert row.broken


def test_the_dense_sets_counted_length_goes_back():
    row = SimpleNamespace(n=10)
    batch = SimpleNamespace(_len={id(row): 13})
    DenseBatch._abort_window(batch, row, 3)
    assert batch._len[id(row)] == 10
