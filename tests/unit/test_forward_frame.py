"""The forward frame (kernels/scope.py ``frame``) hands the hot readers exactly what the slow readers return, at every moment.

A frame resolves every registered switch once per forward; every switch write refreshes it. The check is the equality of
the frame dict with a fresh slow resolution after each kind of write, plus: no scope.flag / lookup call from a reader inside
a frame (the read-once property) and no frame outside a family scope."""

import pytest

from yunshu_engine.blocks import kv as ragged_kv
from yunshu_engine.kernels import (
    arming,
    attn_prefill,
    batch_invariant,
    gdn_prefill,
    nax_prefill,
    scope,
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    scope.reset()
    monkeypatch.setitem(gdn_prefill._STATE, "enabled", True)
    monkeypatch.setitem(gdn_prefill._STATE, "split", False)
    monkeypatch.setitem(gdn_prefill._STATE, "apc_aligned", False)
    monkeypatch.setitem(gdn_prefill._STATE, "chunked", True)
    monkeypatch.setitem(attn_prefill._STATE, "enabled", False)
    monkeypatch.setitem(batch_invariant._STATE, "active", True)
    monkeypatch.setitem(ragged_kv._STATE, "dense_lane", False)
    monkeypatch.setattr(nax_prefill, "_enabled", False)
    monkeypatch.setattr(arming, "_state", arming.Arming())
    yield
    scope.reset()


def _slow() -> dict:
    token = scope._FRAME.set(None)
    try:
        return scope._resolve_all()
    finally:
        scope._FRAME.reset(token)


def _current() -> None:
    assert scope._FRAME.get() == _slow()


def test_every_hot_reader_registers_a_frame_switch():
    expected = {
        "gdn_apc_aligned", "gdn_enabled", "gdn_split_enabled", "gdn_chunked", "attn_enabled", "nax_enabled",
        "bi_active", "dense_lane", "arming_stock_rows", "arming_sum_policy", "arming_sum_reuse",
    }  # fmt: skip
    assert expected <= set(scope._RESOLVERS)


def test_no_frame_outside_a_family_scope_or_after_exit():
    with scope.frame():
        assert scope._FRAME.get() is None
    with scope.family_scope("qwen35"):
        with scope.frame():
            assert scope._FRAME.get() is not None
        assert scope._FRAME.get() is None


def test_frame_values_equal_slow_readers_for_two_families():
    for fam, split in (("qwen35", True), ("qwen4", False)):
        with scope.family_scope(fam):
            scope.put("gdn_enabled", True)
        gdn_prefill.configure_split(split, apc_aligned=split, family=fam)
        scope.set_state(fam, arming_stock_rows=512 if split else 0, dense_lane=split)
    for fam, split in (("qwen35", True), ("qwen4", False)):
        with scope.family_scope(fam):
            outside = (
                gdn_prefill.split_enabled(), gdn_prefill.apc_aligned(), arming.stock_rows(),
                ragged_kv.dense_lane_active(), gdn_prefill._chunked(),
            )  # fmt: skip
            with scope.frame():
                _current()
                inside = (
                    gdn_prefill.split_enabled(), gdn_prefill.apc_aligned(), arming.stock_rows(),
                    ragged_kv.dense_lane_active(), gdn_prefill._chunked(),
                )  # fmt: skip
            assert inside == outside
            assert outside[0] is split


def test_every_kind_of_write_refreshes_the_frame():
    with scope.family_scope("qwen35"):
        with scope.frame():
            _current()
            scope.set_state("qwen35", split=True, apc_aligned=True, gdn_enabled=True)
            _current()
            assert gdn_prefill.split_enabled() and gdn_prefill.apc_aligned()
            scope.set_flag("dense_lane", True)
            _current()
            assert ragged_kv.dense_lane_active()
            ragged_kv.set_dense_lane(False)
            _current()
            assert not ragged_kv.dense_lane_active()
            batch_invariant.set_active(False)
            _current()
            assert not batch_invariant._active()
            arming.install(stock_rows=256, sum_reuse=True)
            _current()
            assert arming.stock_rows() == 256 and arming.sum_reuse()
            with arming.scoped(stock_rows=7, sum_reuse=False):
                _current()
                assert arming.stock_rows() == 7 and not arming.sum_reuse()
            _current()
            assert arming.stock_rows() == 256 and arming.sum_reuse()
            gdn_prefill._STATE["chunked"] = (
                False  # a direct module write (tests, single-model callers)
            )
            _current()
            assert not gdn_prefill._chunked()
            scope.set_state("qwen35", attn_enabled=True)
            _current()
            assert attn_prefill.enabled()
            nax_prefill.disable()
            _current()
            assert not nax_prefill.enabled()
            from yunshu_engine.arch.qwen35.kernels.omlx import (
                qwen35_verify_sdpa_split as seam,
            )

            seam.set_model_row_exact(True)
            _current()
            assert seam._model_row_exact()
            seam.set_model_row_exact(False)


def test_a_nested_family_scope_resolves_slowly_and_the_outer_frame_returns():
    scope.set_state("qwen35", split=True, gdn_enabled=True)
    scope.set_state("qwen4", split=False, gdn_enabled=True)
    gdn_prefill._STATE["enabled"] = True
    with scope.family_scope("qwen35"), scope.frame():
        assert scope.frame_value("gdn_split_enabled") is not scope.MISS
        with scope.family_scope("qwen4"):
            assert scope.frame_value("gdn_split_enabled") is scope.MISS
            assert not gdn_prefill.split_enabled()
        assert gdn_prefill.split_enabled()


def test_readers_inside_a_frame_make_no_scope_calls(monkeypatch):
    scope.set_state("qwen35", split=True, apc_aligned=True, gdn_enabled=True)
    calls = []
    real_flag, real_lookup = scope.flag, scope.lookup
    monkeypatch.setattr(
        scope, "flag", lambda *a, **k: calls.append(a) or real_flag(*a, **k)
    )
    monkeypatch.setattr(
        scope, "lookup", lambda *a, **k: calls.append(a) or real_lookup(*a, **k)
    )
    with scope.family_scope("qwen35"):
        with scope.frame():
            calls.clear()  # the build resolved every switch once
            for _ in range(50):
                gdn_prefill.split_enabled()
                gdn_prefill.apc_aligned()
                gdn_prefill._chunked()
                arming.stock_rows()
                arming.sum_reuse()
                arming.sum_policy()
                batch_invariant._active()
                ragged_kv.dense_lane_active()
                nax_prefill.enabled()
                attn_prefill.enabled()
        assert not calls
        gdn_prefill.split_enabled()
        assert calls  # outside a frame the slow chain still runs


def test_two_contexts_interleaved_each_see_only_their_own_frame():
    import contextlib
    import contextvars

    for fam, split in (("qwen35", True), ("qwen4", False)):
        scope.set_state(
            fam, split=split, gdn_enabled=True, arming_stock_rows=512 if split else 0
        )
    stacks, ctxs = {}, {}
    for fam in ("qwen35", "qwen4"):
        ctxs[fam] = contextvars.Context()
        stacks[fam] = contextlib.ExitStack()

        def enter(fam=fam):
            stacks[fam].enter_context(scope.family_scope(fam))
            stacks[fam].enter_context(scope.frame())

        ctxs[fam].run(enter)

    def read(fam):
        return (
            gdn_prefill.split_enabled(),
            arming.stock_rows(),
            scope._FRAME.get() is not None,
        )

    for _ in range(3):  # interleaved reads, then a write in one context only
        assert ctxs["qwen35"].run(read, "qwen35") == (True, 512, True)
        assert ctxs["qwen4"].run(read, "qwen4") == (False, 0, True)
    ctxs["qwen4"].run(scope.set_state, "qwen4", arming_stock_rows=7)
    assert ctxs["qwen4"].run(read, "qwen4") == (False, 7, True)
    assert ctxs["qwen35"].run(read, "qwen35") == (True, 512, True)
    assert scope._FRAME.get() is None  # the test's own context never held a frame
    for fam in ("qwen35", "qwen4"):
        ctxs[fam].run(stacks[fam].close)
