"""Per-family kernel switches: the active family's saved values are the live module values (no last-loaded-wins)."""

import concurrent.futures

import pytest

from yunshu_engine.blocks.gdn_window import GDNWindowRecurrence
from yunshu_engine.kernels import gdn_prefill, scope


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    scope.reset()
    monkeypatch.setitem(gdn_prefill._STATE, "enabled", True)
    yield
    scope.reset()


def test_a_saved_read_outside_the_scope_fails_when_several_families_are_loaded():
    scope.set_state("qwen35", chunked=True)
    assert (
        scope.lookup("chunked") is True
    )  # one family: unscoped reads still work (single-model server)
    scope.set_state("qwen4", chunked=True)
    with pytest.raises(scope.ScopeError):
        scope.lookup("chunked")


def test_row_exact_is_per_family():
    from yunshu_engine.kernels.omlx import verify_sdpa_split as seam

    seam.set_model_row_exact(False, family="qwen35")
    seam.set_model_row_exact(True, family="qwen4")
    with scope.family_scope("qwen35"):
        assert seam._MODEL_ROW_EXACT is False
    with scope.family_scope("qwen4"):
        assert seam._MODEL_ROW_EXACT is True


def test_scoped_executor_runs_jobs_in_the_family_scope():
    inner = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        ex = scope.ScopedExecutor(inner, lambda: "qwen4")
        assert ex.submit(scope.current).result() == "qwen4"
        assert inner.submit(scope.current).result() is None  # reset after the job
    finally:
        inner.shutdown()


def test_the_engine_executor_is_scoped():
    from types import SimpleNamespace

    from yunshu_engine.engine import Engine

    eng = Engine("scope-test")
    assert scope.current() is None
    eng._hooks = SimpleNamespace(family="qwen4")
    assert eng._executor.submit(scope.current).result() == "qwen4"



def test_chunked_recurrence_is_per_family(monkeypatch):
    monkeypatch.setitem(
        gdn_prefill._STATE, "installed", True
    )  # skip the module patch itself
    monkeypatch.setitem(gdn_prefill._STATE, "chunked", True)
    GDNWindowRecurrence.install(chunked=True, family="qwen35")
    GDNWindowRecurrence.install(chunked=False, family="qwen4")  # installed last
    with scope.family_scope("qwen35"):
        assert gdn_prefill._STATE["chunked"] is True
    with scope.family_scope("qwen4"):
        assert gdn_prefill._STATE["chunked"] is False
    assert (
        scope._BASE["chunked"] is True
    )  # a family install never rewrites the base (pre-scope) value


def test_dense_lane_flag_is_per_family():
    from yunshu_engine.blocks import kv

    with scope.family_scope("qwen35"):
        kv.set_dense_lane(True)
        assert kv.dense_lane_active() is True
    with scope.family_scope("qwen4"):
        assert kv.dense_lane_active() is False
    with scope.family_scope("qwen35"):
        assert kv.dense_lane_active() is True


def test_prefill_enable_switches_and_arming_are_per_family(monkeypatch):
    """One family's runner build (disable) or arming never rewrites another family's switches (served-multi leak)."""
    from yunshu_engine.kernels import arming, attn_prefill, nax_prefill

    monkeypatch.setattr(nax_prefill, "_enabled", False)
    monkeypatch.setitem(attn_prefill._STATE, "enabled", False)
    arming.reset()
    try:
        with scope.family_scope("qwen35"):
            scope.put("nax_enabled", True)
            scope.put("attn_enabled", True)
            scope.put("gdn_enabled", True)
            arming.set_stock_rows(512)
            arming.configure_sum_policy(True)
        with scope.family_scope(
            "qwen4"
        ):  # a second family's load: the runner build disables, its arming differs
            nax_prefill.disable()
            attn_prefill.disable()
            gdn_prefill.disable()
            arming.set_stock_rows(32)
            arming.configure_sum_policy(False)
            assert (
                not nax_prefill.enabled()
                and not attn_prefill.enabled()
                and not gdn_prefill._STATE["enabled"]
            )
            assert arming.stock_rows() == 32 and arming.sum_policy() is False
        with scope.family_scope("qwen35"):
            assert (
                nax_prefill.enabled()
                and attn_prefill.enabled()
                and gdn_prefill._STATE["enabled"]
            )
            assert arming.stock_rows() == 512 and arming.sum_policy() is True
    finally:
        arming.reset()
