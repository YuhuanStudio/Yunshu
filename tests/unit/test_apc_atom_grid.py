"""MS-045: a layer that is not split-invariant keeps APC checkpoints on its prefill atom grid, so a hit restarts where a cold prefill starts an atom."""

import mlx.core as mx
import pytest

from tests.support.apc_manager_support import _coordinator, _mgr
from yunshu_engine.blocks.span import AtomGrid

GRID = AtomGrid(512, 4096, 1024)


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def test_grid_floor_and_membership_follow_the_driver_atoms():
    from types import SimpleNamespace

    from yunshu_engine.round_driver.driver import LONG_CHUNK, LONG_FROM, RoundDriver

    grid = AtomGrid(512, LONG_FROM, LONG_CHUNK)
    drv = SimpleNamespace(long_from=LONG_FROM, long_chunk=LONG_CHUNK, chunk=512)
    for n in (0, 1, 511, 512, 513, 16383, 16384, 16385, 18431, 18432, 40000):
        a = RoundDriver.atom(drv, n)
        assert grid.floor(n) == n // a * a
        assert grid.on(n) == (n > 0 and grid.floor(n) == n)


def test_every_checkpoint_of_a_prompt_sits_on_the_atom_grid():
    manager = _mgr(prefill_grid=GRID)
    c = _coordinator(manager)
    ids = list(range(1, 5200))
    lengths = c.checkpoint_lengths(ids, set())
    assert lengths, "a 5199-token prompt has grid points"
    assert all(GRID.on(n) for n in lengths), lengths
    assert max(lengths) == GRID.floor(len(ids) - 1) or max(lengths) <= len(ids)


def test_a_store_off_the_grid_is_declined_and_a_split_plan_keeps_its_own_rule():
    grid_mgr = _mgr(prefill_grid=GRID)
    c = _coordinator(grid_mgr)
    c.checkpoint_lengths(list(range(1, 3000)), set())
    assert c.store_declines(1000) and not c.store_declines(1024 * 2)
    assert grid_mgr.align_prefill_boundary(1500) == 1024
    split = _mgr(prefill_alignment=64, prefill_grid=GRID)
    assert split.prefill_grid is None and split.align_prefill_boundary(1500) == 1472


def test_no_grid_and_no_alignment_keeps_every_point():
    plain = _mgr()
    assert not plain.aligned_points and plain.align_prefill_boundary(1500) == 1500
