"""Per-family kernel switches: the active family's saved values are the live module values (no last-loaded-wins)."""

import concurrent.futures

import pytest

from yunshu_engine.kernels import gdn_prefill, scope


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    scope.reset()
    monkeypatch.setitem(gdn_prefill._STATE, "enabled", True)
    monkeypatch.setitem(gdn_prefill._STATE, "split", False)
    monkeypatch.setitem(gdn_prefill._STATE, "apc_aligned", False)
    yield
    scope.reset()


def test_two_families_keep_their_own_split_switch():
    for fam in (
        "qwen35",
        "qwen4",
    ):  # each family's own install() enabled the shared GDN kernel inside its scope
        with scope.family_scope(fam):
            scope.put("gdn_enabled", True)
    gdn_prefill.configure_split(True, apc_aligned=True, family="qwen35")
    gdn_prefill.configure_split(True, apc_aligned=False, family="qwen4")  # loaded last
    with scope.family_scope("qwen35"):
        assert gdn_prefill.split_enabled() and gdn_prefill.apc_aligned()
    with scope.family_scope("qwen4"):
        assert gdn_prefill.split_enabled() and not gdn_prefill.apc_aligned()
    gdn_prefill.configure_split(False, family="gemma4")
    with scope.family_scope("gemma4"):
        assert not gdn_prefill.split_enabled()


def test_a_saved_read_outside_the_scope_fails_when_several_families_are_loaded():
    gdn_prefill.configure_split(True, family="qwen35")
    assert (
        scope.lookup("split") is True
    )  # one family: unscoped reads still work (single-model server)
    gdn_prefill.configure_split(True, family="qwen4")
    with pytest.raises(scope.ScopeError):
        scope.lookup("split")


def test_switching_family_changes_the_live_values_and_the_same_family_costs_nothing(
    monkeypatch,
):
    gdn_prefill.configure_split(True, apc_aligned=True, family="qwen35")
    gdn_prefill.configure_split(False, family="qwen4")
    applied = []
    real = scope._apply
    monkeypatch.setattr(
        scope, "_apply", lambda *a, **k: (applied.append(a), real(*a, **k))[1]
    )
    with scope.family_scope("qwen35"):
        assert gdn_prefill._STATE["split"] is True
    n = len(applied)
    with scope.family_scope("qwen35"):  # same family again: no re-apply
        pass
    assert len(applied) == n
    with scope.family_scope("qwen4"):
        assert gdn_prefill._STATE["split"] is False


def test_row_exact_is_per_family():
    from yunshu_engine.arch.qwen35.kernels.omlx import qwen35_verify_sdpa_split as seam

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
    import inspect

    from yunshu_engine import vlm_engine

    assert "ScopedExecutor(" in inspect.getsource(vlm_engine.VLMEngine.__init__)


def test_chunked_recurrence_is_per_family(monkeypatch):
    monkeypatch.setitem(
        gdn_prefill._STATE, "installed", True
    )  # skip the module patch itself
    monkeypatch.setitem(gdn_prefill._STATE, "chunked", True)
    gdn_prefill.install(chunked=True, family="qwen35")
    gdn_prefill.install(chunked=False, family="qwen4")  # installed last
    with scope.family_scope("qwen35"):
        assert gdn_prefill._STATE["chunked"] is True
    with scope.family_scope("qwen4"):
        assert gdn_prefill._STATE["chunked"] is False
    assert (
        scope._BASE["chunked"] is True
    )  # a family install never rewrites the base (pre-scope) value


def test_dense_lane_and_batch_invariant_flags_are_per_family():
    from yunshu_engine.blocks import kv
    from yunshu_engine.kernels import batch_invariant as bi

    with scope.family_scope("qwen35"):
        kv.set_dense_lane(True)
        bi.set_active(False)
        assert kv.dense_lane_active() is True and bi._STATE["active"] is False
    with scope.family_scope("qwen4"):
        assert kv.dense_lane_active() is False and bi._STATE["active"] is True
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
