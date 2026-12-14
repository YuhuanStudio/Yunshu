"""SSD-streaming helpers of the H3 DiT (SPEC-41): ``BlockStreamer.take`` pops exactly one block's keys out of the file
mapping (so the mapping never keeps an evaluated array alive), and ``_blank`` frees a module's parameters. Tiny shapes;
the full-size equality of a streamed and a resident forward is the gpuq parity job."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from yunshu_engine.h3.dit import BlockStreamer, _blank


def test_take_pops_one_block_and_skips_adaln():
    lazy = {
        "blocks.0.attn.qkv_proj.weight": 1,
        "blocks.0.adaln_proj.linear.weight": 2,
        "blocks.1.attn.qkv_proj.weight": 3,
        "blocks.10.attn.qkv_proj.weight": 4,
        "final_layer.norm.weight": 5,
    }
    got = BlockStreamer.take(lazy, "blocks.0.", skip="adaln_proj.")
    assert got == {"attn.qkv_proj.weight": 1}
    # block 1 must not match block 10 and vice versa; the adaln key of block 0 is still in the mapping
    assert BlockStreamer.take(lazy, "blocks.1.") == {"attn.qkv_proj.weight": 3}
    assert BlockStreamer.take(lazy, "blocks.0.adaln_proj.") == {"linear.weight": 2}
    assert set(lazy) == {"blocks.10.attn.qkv_proj.weight", "final_layer.norm.weight"}


def test_blank_frees_the_parameters_but_keeps_the_module():
    m = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 8))
    mx.eval(m.parameters())
    _blank(m)
    assert all(a.size == 1 for _, a in tree_flatten(m.parameters()))
