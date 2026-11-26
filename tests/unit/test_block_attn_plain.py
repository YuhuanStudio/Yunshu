"""plain_gqa block: bit-identical to the module's own forward on a tiny Llama-shaped attention (CPU float32)."""

from __future__ import annotations

import pytest

from tests.support.block_attn_plain_support import (  # noqa: F401,F811
    cpu_device,  # noqa: F401,F811
    inputs,
    mx,
    own_decode,
    run_block,
    tiny_attn,
)

pytest.importorskip("mlx_lm")


from yunshu_engine.blocks import registry  # noqa: E402
from yunshu_engine.blocks.protocol import KVSpec  # noqa: E402


def test_registered_with_the_protocol_surface():
    cls = registry.get("attention", "plain_gqa")
    assert cls is not None and cls.kind == "plain_gqa"
    block = registry.bind("attention", "plain_gqa", tiny_attn(), None, 0)
    assert block.kv_spec() == KVSpec("slot_ragged", 1, 32)


def test_one_row_and_a_batch_are_bit_identical_to_the_modules_own_forward():
    attn = tiny_attn()
    block = registry.bind("attention", "plain_gqa", attn, None, 0)
    prefixes, tokens = inputs()
    out, slots, ids = run_block(block, attn, prefixes, tokens)
    for r, (p, t) in enumerate(zip(prefixes, tokens, strict=True)):
        want, keys, _, _ = own_decode(attn, p, t)
        assert mx.array_equal(out[r], want[0])
        n = p.shape[1]
        assert mx.array_equal(
            slots.k[0][ids[r], :, n : n + 1, :], keys[0, :, n : n + 1, :]
        )
        solo, _, _ = run_block(block, attn, [p], [t])
        assert mx.array_equal(
            solo[0], out[r]
        )  # a row's bits do not depend on the others
