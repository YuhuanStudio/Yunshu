"""The shared invariant module takes its family's verify arithmetic from the caller, never imports it."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx_vlm")


def test_the_qwen35_family_supplies_its_one_row_scope() -> None:
    from yunshu_engine.kernels import omlx

    got = omlx.invariant_providers()
    assert got.serial_scope is omlx.serial_verify_scope


def test_install_requires_the_providers() -> None:
    from yunshu_engine.kernels import batch_invariant

    with pytest.raises(TypeError):
        batch_invariant.install(object())  # type: ignore[call-arg]
