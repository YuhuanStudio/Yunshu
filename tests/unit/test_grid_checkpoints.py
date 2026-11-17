"""A layer whose prefill is not split-invariant keeps APC checkpoints on the atom grid only."""

from __future__ import annotations

from yunshu_engine.blocks.span import grid_checkpoints


def atom(pos: int) -> int:
    return 512


def test_a_non_invariant_layer_drops_off_grid_checkpoints():
    # 42 is a template head, 21400 a reply end: a cache-off prefill has no cut there
    assert grid_checkpoints([42, 512, 21400, 21504], atom, False) == [512, 21504]


def test_a_split_invariant_layer_keeps_every_checkpoint():
    assert grid_checkpoints([42, 512, 21400], atom, True) == [42, 512, 21400]


def test_the_grid_follows_the_atom_size_of_the_cell():
    big = lambda pos: 2048 if pos >= 1024 else 512  # noqa: E731
    assert grid_checkpoints([512, 1024, 2048, 3072], big, False) == [512, 1024, 2048]
