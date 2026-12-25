"""KV quantization options (auto, 2/3/4 bit) and the wired limit on the round driver (parity rows 50-52, 74).

Lossy KV is a user option (``YUNSHU_KV_PRECISION`` / model_settings ``kv_precision``): a row is quantized
once when it joins the decode batch, the model's own attention reads the dequantized K/V, and the row's reply cache
never enters the lossless prefix-cache namespace. Large models hold the raised wired limit while generating.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_vlm.models.cache import KVCache

from yunshu_engine import settings
from yunshu_engine.kernels import quant_kv
from yunshu_engine.round_driver import generic


def _kv(tokens=70, heads=2, dim=64, seed=0):
    mx.random.seed(seed)
    c = KVCache()
    k = mx.random.normal((1, heads, tokens, dim)).astype(mx.bfloat16)
    v = mx.random.normal((1, heads, tokens, dim)).astype(mx.bfloat16)
    c.update_and_fetch(k, v)
    return c, k, v


@pytest.mark.parametrize("bits,tol", [(8, 0.02), (4, 0.25), (3, 0.5), (2, 1.2)])
def test_quant_row_cache_reads_back_within_the_width_error(bits, tol):
    c, k, v = _kv()
    q = quant_kv.QuantRowCache.from_kv(c, bits)
    assert q.offset == 70 and q.nbytes < c.nbytes
    dk, dv = q.dequantized()
    assert dk.shape == k.shape
    assert float(mx.abs(dk.astype(mx.float32) - k.astype(mx.float32)).mean()) < tol
    assert float(mx.abs(dv.astype(mx.float32) - v.astype(mx.float32)).mean()) < tol


def test_quant_row_cache_appends_returns_dequantized_and_trims():
    c, k, v = _kv(tokens=10)
    q = quant_kv.QuantRowCache.from_kv(c, 4)
    nk = mx.random.normal((1, 2, 300, 64)).astype(
        mx.bfloat16
    )  # past the first capacity block
    gk, gv = q.update_and_fetch(nk, nk)
    assert q.offset == 310 and gk.shape == (1, 2, 310, 64) and gv.shape == gk.shape
    assert q.is_trimmable()
    q.trim(5)
    assert q.offset == 305
    # not mlx-lm's quantized-attention dispatch attribute
    assert not hasattr(q, "bits")


def test_row_bits_options_and_gates():
    c, _, _ = _kv()
    assert quant_kv.row_bits("bf16", [c], 10**9) is None
    assert quant_kv.row_bits("int8", [c], 10**9) is None
    assert quant_kv.row_bits("q3", [c], 1) == 3
    assert quant_kv.row_bits("auto", [c], 100) is None  # a small KV stays lossless
    per_tok = quant_kv.kv_bytes_per_token([c])
    assert per_tok == 2 * 2 * 64 * 2
    assert quant_kv.row_bits("auto", [c], quant_kv.AUTO_GATE_BYTES // per_tok) == 8
    odd, _, _ = _kv(dim=32)  # head size the group does not divide: bf16
    assert quant_kv.row_bits("q4", [odd], 1) is None


def _row(tokens=70, max_tokens=16):
    c, _, _ = _kv(tokens=tokens)
    return SimpleNamespace(
        req=SimpleNamespace(max_tokens=max_tokens),
        cache=[c, nn.Identity()],
        n=tokens,
        slot=None,
    )


@pytest.mark.parametrize("fmt,bits", [("q2", 2), ("q3", 3), ("q4", 4)])
def test_generic_batch_quantizes_a_row_when_it_joins(fmt, bits):
    batch = generic.GenericBatch(nn.Module(), fmt)
    row = _row()
    batch.join([row])
    assert (
        isinstance(row.cache[0], quant_kv.QuantRowCache)
        and row.cache[0].kv_bits == bits
    )
    assert (
        row.cache[1].__class__ is nn.Identity
    )  # other layer kinds keep their own caches
    assert row.kv_quantized is True
    assert all(isinstance(a, mx.array) for a in generic.cache_arrays(row.cache[:1]))
    assert (
        len(generic.cache_arrays(row.cache[:1])) == 6
    )  # codes, scales and biases of K and V


def test_generic_batch_auto_leaves_a_small_row_lossless_and_bf16_never_quantizes():
    for fmt in ("auto", "bf16"):
        row = _row()
        generic.GenericBatch(nn.Module(), fmt).join([row])
        assert type(row.cache[0]) is KVCache
        assert not getattr(row, "kv_quantized", False)


def test_generic_batch_auto_quantizes_once_the_row_reaches_the_gate(monkeypatch):
    monkeypatch.setattr(quant_kv, "AUTO_GATE_BYTES", 1024)
    row = _row()
    generic.GenericBatch(nn.Module(), "auto").join([row])
    assert (
        isinstance(row.cache[0], quant_kv.QuantRowCache) and row.cache[0].kv_bits == 8
    )
    assert row.kv_quantized is True


def test_unknown_kv_format_is_refused():
    with pytest.raises(ValueError):
        generic.GenericBatch(nn.Module(), "q5")


def test_text_kv_format_carries_every_documented_option(tmp_path):
    from yunshu_engine.engine import Engine

    expect = {
        "auto": "auto",
        "q2": "q2",
        "q3": "q3",
        "q4": "q4",
        "int8": "int8",
        "bf16": "bf16",
    }
    try:
        for value, fmt in expect.items():
            settings.set_override("YUNSHU_KV_PRECISION", value)
            assert Engine._text_kv_format(tmp_path) == fmt
    finally:
        settings.clear_overrides()
    assert Engine._text_kv_format(tmp_path) == "bf16"  # lossless default unchanged


def _finished_row(quantized):
    job = SimpleNamespace(
        driver=SimpleNamespace(kv_format="q4", dflash=None), overflowed=False
    )
    return SimpleNamespace(
        req=SimpleNamespace(
            handle=job, use_apc=True, cache_store=True, ids=[1, 2], key_ids=None
        ),
        apc=object(),
        cache=[object()],
        drafting=False,
        context=[1, 2, 3],
        salt=0,
        kv_quantized=quantized,
    )


def test_a_quantized_rows_reply_cache_is_not_stored(monkeypatch):
    from yunshu_engine.batch_runner import BatchRunner

    for quantized, expect_stored in ((True, False), (False, True)):
        row = _finished_row(quantized)
        runner = BatchRunner(model=None, processor=None)
        stored = []
        runner._reasoning_tail_skipped = lambda r: False
        runner._defer_decode_cache = lambda group, job, caches=None, s=stored: s.append(
            caches
        )
        runner._decode_pending_job = lambda row=row: row.req.handle
        try:
            settings.set_override("YUNSHU_NEXT_TURN_PREFILL", "decode")
            runner._driver_store_decode(row)
        finally:
            settings.clear_overrides()
        assert bool(stored) is expect_stored
