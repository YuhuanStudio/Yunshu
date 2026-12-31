"""Vendored oMLX verify kernels install once and arm only inside MTP verify."""

import pytest

pytest.importorskip("mlx_vlm.speculative.mtp")


def test_apply_installs_and_is_idempotent(monkeypatch):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_vlm.speculative.mtp as mtp

    from yunshu_engine.kernels import omlx
    from yunshu_engine.kernels.model_bindings import prepare
    from yunshu_engine.kernels.omlx import verify_qmm

    model = nn.Module()
    verifier = prepare(model)
    applied = omlx.apply(model, verifier)
    assert applied["gdn_prework"] == mx.metal.is_available()
    assert applied["sdpa_split"] == mx.metal.is_available()
    assert applied["verify_qmm"]
    wrapped = mtp._mtp_verify_target
    assert getattr(wrapped, "_yunshu_armed", False)
    assert omlx.apply(model, verifier) is applied
    assert mtp._mtp_verify_target is wrapped

    seen = []
    inner = wrapped.__closure__
    # Only row-exact mode is armed during verify, and it is cleared afterwards.
    original = next(c.cell_contents for c in inner if callable(c.cell_contents))
    monkeypatch.setattr(
        mtp, "_mtp_verify_target", wrapped
    )  # keep the wrapper installed
    import types

    probe = types.SimpleNamespace(
        run=lambda *a, **k: seen.append(
            (verify_qmm._is_armed(), verify_qmm.is_row_exact_armed())
        )
    )
    for cell in inner:
        if cell.cell_contents is original:
            cell.cell_contents = probe.run
    try:
        omlx._STATE["row_exact"] = True
        wrapped()
        omlx._STATE["row_exact"] = False
        wrapped()
    finally:
        for cell in inner:
            if cell.cell_contents is probe.run:
                cell.cell_contents = original
    assert seen == [(False, True), (False, False)]
    assert verify_qmm._is_armed() is False
    assert verify_qmm.is_row_exact_armed() is False
