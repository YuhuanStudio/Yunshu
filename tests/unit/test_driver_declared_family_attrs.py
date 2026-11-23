"""The driver asks the batch / head / layer for declared attributes instead of comparing exact types or importing kernels."""

from types import SimpleNamespace

from yunshu_engine.arch import registry
from yunshu_engine.arch.qwen4 import adapter as fn_adapter
from yunshu_engine.arch.qwen35 import adapter as packed_adapter
from yunshu_engine.arch.qwen35.decode_batch import DecodeBatch
from yunshu_engine.arch.qwen35.dflash import DFlashBatch
from yunshu_engine.arch.qwen35.mtp import MTPHead
from yunshu_engine.kernels import group_sums
from yunshu_engine.round_driver import dense, generic
from yunshu_engine.round_driver import layer as layer_mod
from yunshu_engine.round_driver.composed import ComposedLayer
from yunshu_engine.round_driver.decode_set import DecodeSet


def test_only_the_packed_slot_set_declares_packed_slot_rows():
    assert DecodeBatch.packed_slot_rows is True
    for cls in (DecodeSet, DFlashBatch, dense.DenseBatch, generic.GenericBatch):
        assert cls.packed_slot_rows is False, cls
    from yunshu_engine.arch.qwen4 import flashnext

    assert flashnext.FlashNextBatch.packed_slot_rows is False


def test_only_the_mtp_head_republishes_slots():
    assert MTPHead.republishes_slots is True
    assert not getattr(SimpleNamespace(), "republishes_slots", False)


def test_clear_verify_state_is_a_noop_by_default_and_clears_both_tables_for_packed_and_flash_next(
    monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        packed_adapter, "clear_group_sums", lambda: calls.append("packed")
    )
    lm = SimpleNamespace()
    assert layer_mod._LayerBase(lm).clear_verify_state() is None and not calls
    ComposedLayer(registry.adapter("qwen3_5"), lm).clear_verify_state()
    assert calls == ["packed"]
    monkeypatch.setattr(fn_adapter, "clear_group_sums", lambda: calls.append("fn"))
    ComposedLayer(registry.adapter("flash_next"), lm).clear_verify_state()
    assert calls == ["packed", "fn"]


def test_clear_group_sums_clears_the_q8_and_q4_tables(monkeypatch):
    from yunshu_engine.kernels.omlx import qwen35_verify_qmm as q8
    from yunshu_engine.kernels.omlx_q4 import qwen35_verify_qmm as q4

    hit = []
    monkeypatch.setattr(q8, "clear_group_sums", lambda: hit.append("q8"))
    monkeypatch.setattr(q4, "clear_group_sums", lambda: hit.append("q4"))
    group_sums.clear_group_sums()
    assert hit == ["q8", "q4"]
