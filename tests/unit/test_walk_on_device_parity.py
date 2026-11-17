"""Flash-Next's device-side chain walk is the shared accept rule (blocks/speculative.py) on the GPU."""

from __future__ import annotations

import random

import mlx.core as mx

from yunshu_engine.arch.qwen4.flashnext_dflash import walk_on_device
from yunshu_engine.blocks.speculative import Proposal, accept, accepted_length


def _cases():
    rng = random.Random(7)
    for _ in range(300):
        width = rng.randint(1, 9)
        window = [rng.randint(0, 3) for _ in range(width)]
        target = [rng.randint(0, 3) for _ in range(width)]
        # make some windows accept a prefix of random length
        for j in range(rng.randint(0, width - 1)):
            window[j + 1] = target[j]
        yield window, target


def test_walk_on_device_matches_accepted_length_and_accept():
    for window, target in _cases():
        used, bonus = walk_on_device(
            mx.array(window, dtype=mx.int32), mx.array(target, dtype=mx.int32)
        )
        keep = accepted_length(window, target)
        assert int(used.item()) == keep
        assert int(bonus.item()) == target[keep - 1]
        acc = accept(window[0], Proposal(tuple(window[1:])), target)
        assert len(acc.path) == keep and acc.tokens[-1] == int(bonus.item())
        assert list(acc.tokens) == target[:keep]
