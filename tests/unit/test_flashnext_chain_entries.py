"""Characterization: the argument checks and the abort-on-failure rule of Flash-Next's chain verify dispatch (plain and capture modes)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_vlm")
import mlx.core as mx  # noqa: E402

from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402


@pytest.fixture(autouse=True)
def _unfused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(flashnext, "_fused_ready", lambda lm, dtype: False)
    monkeypatch.setattr(flashnext, "_compute_dtype", lambda lm: mx.bfloat16)
    monkeypatch.setattr(flashnext, "_note_unfused", lambda lm, dtype: None)


def _entries():
    return {
        "chain_forward": lambda lm, toks, caches: flashnext.chain_forward(
            lm, toks, caches
        ),
        "chain_forward_capture": lambda lm, toks, caches: flashnext.chain_forward(
            lm, toks, caches, None, (1,)
        ),
    }


@pytest.mark.parametrize("name", ["chain_forward", "chain_forward_capture"])
def test_empty_or_mismatched_rows_are_rejected(name: str) -> None:
    call = _entries()[name]
    lm = SimpleNamespace(model=object())
    tok = mx.zeros((1, 2), dtype=mx.int32)
    with pytest.raises(ValueError, match="matching nonempty tokens and caches"):
        call(lm, [], [])
    with pytest.raises(ValueError, match="matching nonempty tokens and caches"):
        call(lm, [tok], [object(), object()])


@pytest.mark.parametrize("name", ["chain_forward", "chain_forward_capture"])
def test_shared_cache_is_rejected(name: str) -> None:
    call = _entries()[name]
    lm = SimpleNamespace(model=object())
    tok = mx.zeros((1, 2), dtype=mx.int32)
    shared = object()
    with pytest.raises(ValueError, match="independent caches"):
        call(lm, [tok, tok], [shared, shared])


def test_capture_aborts_every_opened_transaction_when_a_later_row_fails() -> None:
    aborted: list[int] = []

    class Tx:
        def __init__(self, i):
            self.i = i

        def abort(self):
            aborted.append(self.i)

    calls = {"n": 0}

    def verify(t, c, ids):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("boom")
        return [], mx.zeros((1, 1, 1)), Tx(calls["n"])

    lm = SimpleNamespace(model=object(), speculative_verify_dflash_hidden=verify)
    tok = mx.zeros((1, 1), dtype=mx.int32)
    with pytest.raises(RuntimeError, match="boom"):
        flashnext.chain_forward(
            lm, [tok] * 3, [object(), object(), object()], None, (1,)
        )
    assert aborted == [1, 2]


def test_plain_mode_refuses_more_positions_than_the_shared_node_budget() -> None:
    from yunshu_engine.blocks.speculative import DRIVER_MAX_ROWS

    lm = SimpleNamespace(model=object())
    width = flashnext.PACK_ROWS
    rows = DRIVER_MAX_ROWS // width + 1
    toks = [mx.zeros((1, width), dtype=mx.int32) for _ in range(rows)]
    with pytest.raises(
        ValueError, match="chain forward exceeds the shared node budget"
    ):
        flashnext.chain_forward(lm, toks, [object() for _ in toks])


def test_plain_mode_refuses_an_over_wide_row() -> None:
    lm = SimpleNamespace(model=object())
    tok = mx.zeros((1, flashnext.PACK_ROWS + 1), dtype=mx.int32)
    with pytest.raises(ValueError, match="1..PACK_ROWS positions per row"):
        flashnext.chain_forward(lm, [tok], [object()])
