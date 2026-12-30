"""The g13/g14 threadgroup-cap gate (SPEC-47 L153, omlx e03190e3 parity).

M1/M2 GPUs (applegpu_g13/g14) cap threadgroups at 896 for high-register
pipelines; the Qwen4 QSA kernels bake 1024 threads into their work distribution
(strided attend x2, the batched select, the batched attend slots), so on those
GPUs the launches fail at runtime — omlx #5089 saw exactly that on their combine
kernels and kept g13/g14 on the stock path. The gate reads the one caps
definition (``DeviceCaps.threadgroup_capped``), and the four entries of the QSA
lane step aside on a capped GPU: the two installs keep upstream's kernels (the
whole per-row flow stays upstream), and the batched select plan and the batched
attend decline to their per-row flows. M3 (g15) and later give every pipeline
1024, so the served fleet (M5 Max g17, M3 Max g15) never trips the gate and the
served path is unchanged.
"""

from __future__ import annotations

import logging

import pytest

from yunshu_engine.arch.qwen4.kernels import (
    qsa_attn_slots,
    qsa_decode_strided,
    qsa_fused_select,
)
from yunshu_engine.kernels import gpu_probe, select


def _declines(who: str) -> dict[str, int]:
    return {
        r: n
        for (op, impl, r), n in select.declines().items()
        if (op, impl) == ("qsa", who)
    }


def _caps(arch: str, name: str = "Apple M1 Max"):
    return gpu_probe.build_caps(
        {"architecture": arch, "device_name": name},
        os_version="26.2",
        mlx_version="0.32.4",
        metallib_nax=True,
    )


@pytest.fixture
def with_caps(monkeypatch):
    def use(caps):
        monkeypatch.setattr(gpu_probe, "caps", lambda: caps)

    return use


@pytest.fixture(autouse=True)
def _clean_upstream_state():
    """The sibling QSA install tests leave their kernels patched for the rest of the
    worker process, so a test here can start from already-patched modules. Snapshot the
    three attributes the installs touch, restore the upstream originals for the duration
    of the test (the gate assertions need a clean slate), and put the prior state back
    afterwards: this file is order-independent and changes what no other test sees."""
    qsa_kernel = qsa_decode_strided._upstream()
    language = qsa_fused_select._language()
    dispatch_owner = qsa_decode_strided._language_module()
    saved = (
        qsa_kernel.qsa_sparse_attention,
        language.Qwen4ExpQSAIndexer.select_from_projected,
        dispatch_owner.dispatch_qsa_attention,
    )
    # the PatchSets' records go back with the values: a value written back by hand has no record, and the next
    # uninstall() cannot take it off (the next test then starts from a patched module)
    patchsets = (qsa_decode_strided._PATCHES, qsa_fused_select._PATCHES)
    records = [list(p._saved) for p in patchsets]
    qsa_decode_strided.uninstall()
    qsa_fused_select.uninstall()
    yield
    qsa_decode_strided.uninstall()
    qsa_fused_select.uninstall()
    for patchset, saved_records in zip(patchsets, records, strict=True):
        patchset._saved[:] = saved_records
    qsa_kernel.qsa_sparse_attention = saved[0]
    language.Qwen4ExpQSAIndexer.select_from_projected = saved[1]
    dispatch_owner.dispatch_qsa_attention = saved[2]


class TestPredicate:
    @pytest.mark.parametrize(
        "arch,expected",
        [
            ("applegpu_g13px", True),  # M1
            ("applegpu_g14r", True),  # M2
            ("applegpu_g15s", False),  # M3 — gives every pipeline 1024
            ("applegpu_g17s", False),  # M5 — the served studio
            ("applegpu_g18p", False),
            ("air64_v1", False),  # paravirtual: unknown generation, status quo
        ],
    )
    def test_the_predicate_reads_the_generation(self, arch, expected):
        assert _caps(arch).threadgroup_capped is expected


class TestCappedGpu:
    def test_the_installs_keep_the_upstream_kernels(self, with_caps):
        with_caps(_caps("applegpu_g13px"))
        qsa_kernel = qsa_decode_strided._upstream()
        before = qsa_kernel.qsa_sparse_attention
        qsa_decode_strided.install()
        assert qsa_kernel.qsa_sparse_attention is before
        assert not getattr(before, "_yunshu_strided", False)
        language = qsa_fused_select._language()
        select_before = language.Qwen4ExpQSAIndexer.select_from_projected
        qsa_fused_select.install(None)
        assert language.Qwen4ExpQSAIndexer.select_from_projected is select_before

    def test_the_skipped_install_logs(self, with_caps, caplog):
        with_caps(_caps("applegpu_g14r"))
        with caplog.at_level(logging.WARNING):
            qsa_decode_strided.install()
        assert "caps threadgroups" in caplog.text

    def test_the_batched_plans_decline_before_they_touch_anything(self, with_caps):
        with_caps(_caps("applegpu_g14r"))
        # The gate is the first check: the arguments are never touched, and the
        # decline is counted like every other whole-batch decline.
        declines = _declines("attn_slots")
        before = declines.get("threadgroup cap", 0)
        assert (
            qsa_attn_slots.attend_slots(
                None, None, None, None, None, scale=1.0, block_size=64
            )
            is None
        )
        assert _declines("attn_slots").get("threadgroup cap", 0) == before + 1
        planned = _declines("planned")
        before = planned.get("threadgroup cap", 0)
        assert (
            qsa_fused_select.plan_rows_selection(None, None, [], [], [], 1, {}) is None
        )
        assert _declines("planned").get("threadgroup cap", 0) == before + 1


class TestNonCappedGpu:
    def test_the_declines_do_not_fire_on_the_served_generations(self, with_caps):
        with_caps(_caps("applegpu_g17s", name="Apple M5 Max"))
        declines = _declines("attn_slots")
        before = declines.get("threadgroup cap", 0)
        # An empty batch declines on its own contract (slot count), not the cap.
        assert (
            qsa_attn_slots.attend_slots(
                None, [], None, None, None, scale=1.0, block_size=64
            )
            is None
        )
        assert _declines("attn_slots").get("threadgroup cap", 0) == before

    def test_the_installs_proceed_on_a_non_capped_gpu(self, with_caps):
        with_caps(_caps("applegpu_g17s", name="Apple M5 Max"))
        qsa_kernel = qsa_decode_strided._upstream()
        before = qsa_kernel.qsa_sparse_attention
        try:
            qsa_decode_strided.install()
            assert getattr(qsa_kernel.qsa_sparse_attention, "_yunshu_strided", False)
        finally:
            qsa_decode_strided.uninstall()
        assert qsa_kernel.qsa_sparse_attention is before
