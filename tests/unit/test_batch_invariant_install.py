"""batch_invariant keeps the installed flag, the family providers and the no-fused-greedy decode rule."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")


@pytest.fixture
def bi(monkeypatch):
    from yunshu_engine.kernels import batch_invariant

    monkeypatch.setitem(batch_invariant._STATE, "installed", False)
    monkeypatch.setitem(batch_invariant._STATE, "providers", None)
    yield batch_invariant
    batch_invariant.uninstall()


def test_install_sets_the_flag_providers_and_drops_the_fused_greedy_decode(bi):
    providers = bi.Providers(serial_scope=None)
    lm = SimpleNamespace(fused_greedy_decode=lambda *a: None)
    out = bi.install(lm, providers=providers)
    assert out  # kernels["invariant"] is read as a flag
    assert bi.is_installed() and bi._STATE["providers"] is providers
    assert lm.fused_greedy_decode is None


def test_uninstall_clears_the_flag(bi):
    bi.install(SimpleNamespace(), providers=bi.Providers())
    bi.uninstall()
    assert not bi.is_installed()


def test_nothing_of_the_dead_active_route_is_left(bi):
    assert "active" not in bi._STATE
    for name in ("set_active", "invariant_linear", "mark_target", "scaled_rows"):
        assert not hasattr(bi, name)
