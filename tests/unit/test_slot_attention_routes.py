"""PU-4 I-5 (design first): which (T, rows, KV format) reaches which attention kernel today, pinned as source facts.

The five census entries are not five copies of one operation; they sit on different bit contracts:

| entry | cache | T | kernel |
|---|---|---|---|
| blocks/kv._attention | one-row dense-lane KVCache (B==1, L <= window) | <= window | dense_lane_attention, else stock sdpa |
| blocks/kv.dense_lane_attention | one-row KVCache | <= window | ragged tile (D==256, G<=8, tile_ready) else ragged auto |
| blocks/kv.slot_attention | Slots (dense layer rows) | any | bf16: stock sdpa per window position; int8: ragged per_head |
| round_driver/batch.attend | Slots (packed Qwen3.5 rows) | any | bf16/int8: ragged tile (G<=8, tile_ready) else ragged auto; fp16/fp32: stock sdpa with a mask |
| kernels/ragged_attention.ragged_decode_attention | slot buffers | <= 8 direct; wider: groups of 8 with impl="tile" | the ragged kernels |

A single ``slot_attention(q, cache, plan)`` entry would dispatch to these same kernels, so the move is a naming and call-site change; a
merge of the arithmetic is not possible (stock-sdpa-per-position equals a lone decode, the ragged tile family reduces keys in another order).
This file freezes the routing so a later move keeps it; a source change here is a routing change and needs a decision."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"


def _fn(path: str, name: str) -> str:
    src = (ROOT / path).read_text()
    m = re.search(rf"^def {name}\(.*?(?=^def |^class |\Z)", src, re.S | re.M)
    assert m, name
    return re.sub(r"\s+", " ", m.group(0))


def test_slot_attention_bf16_is_stock_sdpa_per_position_and_int8_is_ragged_per_head():
    f = _fn("blocks/kv.py", "slot_attention")
    assert 'impl="per_head"' in f and "if slots.int8:" in f
    assert "for j in range(T):" in f and "n_j = n0 + j + 1" in f
    assert (
        "mx.fast.scaled_dot_product_attention( q[b : b + 1, :, j : j + 1]," in f
        and "mask=None" in f
    )


def test_batch_attend_picks_the_tile_family_and_keeps_a_masked_sdpa_for_non_bf16():
    f = _fn("round_driver/batch.py", "attend")
    assert "tile = ra.tile_serves(D, H // HKV, T, slots.int8)" in f
    assert (
        "if not slots.int8 and (queries.dtype != mx.bfloat16 or keys.dtype != mx.bfloat16):"
        in f
    )
    assert (
        "fallbacks.record(" in f
        and '"ragged_attention_dtype"' in f
        and "mask=mask[:, None, :, :]" in f
    )


def test_dense_lane_attention_tile_condition():
    f = _fn("blocks/kv.py", "dense_lane_attention")
    assert "tile = tile_serves(" in f
    assert 'impl="tile" if tile else "auto"' in f


def test_ragged_decode_attention_groups_wide_windows_by_eight_and_requires_tile():
    f = _fn("kernels/ragged_attention.py", "ragged_decode_attention")
    assert "if T <= TILE_TOKENS:" in f
    assert 'if impl != "tile" or T > MAX_WINDOW:' in f
    assert "for g in range(0, T, TILE_TOKENS):" in f


def test_the_one_token_kernel_serves_plain_steps_of_small_head_groups(monkeypatch):
    from yunshu_engine.kernels import ragged_attention as ra

    monkeypatch.setattr(ra, "tile_ready", lambda: True)
    assert not ra.tile_serves(256, 4, 1)  # Qwen3.5-9B, a plain step
    assert not ra.tile_serves(256, 6, 1)  # Qwen3.8-27B
    assert ra.tile_serves(256, 4, 2)  # its verify window
    assert ra.tile_serves(256, 8, 1)  # MiniCPM-o 5.5
    assert ra.tile_serves(256, 4, 1, q8=True)
    assert not ra.tile_serves(128, 8, 4)
