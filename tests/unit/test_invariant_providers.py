"""The shared invariant-kernel modules take their family's verify kernels from the caller, never import them."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx_vlm")


def test_batch_invariant_routes_through_the_providers_it_was_installed_with(
    monkeypatch,
) -> None:
    from yunshu_engine.kernels import batch_invariant

    marker = object()
    providers = batch_invariant.Providers(
        qmm=marker, pack_projections=lambda *a, **k: 0, packed_linear=None
    )
    monkeypatch.setitem(batch_invariant._STATE, "providers", providers)
    assert batch_invariant._sg8() is marker


def test_lane_layers_take_the_qmm_module_from_install(monkeypatch) -> None:
    from yunshu_engine.kernels import lane_layers

    marker = object()
    monkeypatch.setitem(
        lane_layers._STATE, "installed", True
    )  # idempotent branch: no patching of mlx-vlm here
    monkeypatch.setitem(lane_layers._STATE, "qmm", None)
    assert lane_layers.install(marker) is True
    assert lane_layers._qmm() is marker


def test_the_qwen35_family_supplies_its_omlx_kernels() -> None:
    from yunshu_engine.arch.qwen35.kernels import omlx
    from yunshu_engine.arch.qwen35.kernels.omlx import (
        qwen35_packed_linear,
        qwen35_verify_qmm,
    )

    got = omlx.invariant_providers()
    assert got.qmm is qwen35_verify_qmm
    assert got.packed_linear is qwen35_packed_linear
    assert got.pack_projections is omlx.pack_projections


def test_install_requires_the_providers() -> None:
    from yunshu_engine.kernels import batch_invariant

    with pytest.raises(TypeError):
        batch_invariant.install(object())  # type: ignore[call-arg]
