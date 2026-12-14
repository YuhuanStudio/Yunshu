"""SPEC-39 experiment flags: the drafter position cap of Flash-Next DFlash2."""

from types import SimpleNamespace

from yunshu_engine import settings
from yunshu_engine.arch.qwen4.flashnext_dflash import FlashNextDFlash


def _rows(block_size: int):
    return SimpleNamespace(
        draft=SimpleNamespace(config=SimpleNamespace(block_size=block_size))
    )


def test_positions_follow_the_drafter_block_by_default():
    assert settings.get("YUNSHU_DFLASH_POSITIONS") == 0
    assert FlashNextDFlash.positions.fget(_rows(8)) == 7


def test_positions_cap_never_exceeds_the_block(monkeypatch):
    monkeypatch.setenv("YUNSHU_DFLASH_POSITIONS", "3")
    assert FlashNextDFlash.positions.fget(_rows(8)) == 3
    monkeypatch.setenv("YUNSHU_DFLASH_POSITIONS", "20")
    assert FlashNextDFlash.positions.fget(_rows(8)) == 7


def _batch():
    batch = object.__new__(FlashNextDFlash)
    batch.draft = SimpleNamespace(config=SimpleNamespace(block_size=8))
    batch.depth_tables = {}
    batch.head, batch.plain_steps, batch.copy_rows = None, 0, None
    batch._plain_stamp, batch._plain_run, batch._lane_prev = None, 0, None
    return batch


def _row(ctx=0, keyed=None, **kw):
    base = dict(
        done=ctx,
        generated=5,
        keyed=keyed,
        drafting=True,
        force=False,
        hslot=None,
        req=SimpleNamespace(max_tokens=100, guide=None),
    )
    return SimpleNamespace(**{**base, **kw})


def test_depth_tables_are_per_mode_bucket_and_pack_size_and_shared_by_rows():
    batch = _batch()
    a, b = _row(100), _row(300)
    assert batch.depth(a, 1) is batch.depth(b, 1)
    assert batch.depth(a, 1) is not batch.depth(a, 8)
    assert batch.depth(a, 1) is not batch.depth(_row(5000), 1)
    assert batch.depth(a, 1) is not batch.depth(_row(100, keyed=object()), 1)


def test_the_ceiling_is_what_the_pack_can_verify():
    batch = _batch()
    assert batch.cap(1) == 7  # the drafter's block minus the root
    assert batch.cap(8) == 1  # 16 verify rows: a root and one draft for each of 8 rows
    assert batch.cap(16) == 0


def test_plain_is_width_zero_of_the_depth_table():
    batch = _batch()
    row = _row()
    batch.rows = [row]
    driver = SimpleNamespace(_forced_window=lambda r, n: [])
    table = batch.depth(row, 1)
    # nothing is known: the table sweeps its widths, the ceiling first
    assert batch.wants_plain(driver) is False and batch.width == 7
    # the plain step has the best realized rate
    for width, tokens, ms in (
        (7, 2.0, 30.0),
        (0, 1.0, 8.0),
        (3, 2.0, 30.0),
        (1, 1.5, 20.0),
    ):
        for _ in range(8):
            table.record(width, tokens, ms)
    table._hold_left = 0
    assert table.best(7) == 0
    assert batch.wants_plain(driver) is True and batch.plain_steps == 1
    row.req.max_tokens = 6  # nothing left to draft for
    assert batch.wants_plain(driver) is True
    batch.rows = []
    assert batch.wants_plain(driver) is False


def test_a_lane_round_is_filed_with_its_period_and_tokens():
    batch = _batch()
    table = batch.depth(_row(), 1)
    table.record(3, 0.0, 0.0)  # arrives at width 3
    table._skip = 0  # past the warm-up rounds
    batch._lane_prev = (10.0, table, 3, 2.5)
    batch._file_period(10.05)
    assert abs(table.stats[3][5] - 50.0) < 1e-6 and table.stats[3][4] == 2.5
    assert batch._lane_prev is None
    batch._file_period(11.0)  # a period is filed once
    assert table.stats[3][2] == 1
