"""T-87: a load-time monkeypatch records what it replaced so it can be restored (kernels/patching.PatchSet)."""

import sys
import types

import pytest

from yunshu_engine.kernels import sdpa_chunk
from yunshu_engine.kernels.patching import PatchSet


def test_patch_set_restores_values_and_removes_added_attributes() -> None:
    o = types.SimpleNamespace(a=1)
    p = PatchSet()
    p.setattr(o, "a", 2)
    p.setattr(o, "b", 3)
    p.setattr(o, "a", 4)
    assert (o.a, o.b) == (4, 3)
    p.restore()
    assert o.a == 1 and not hasattr(o, "b")
    p.restore()  # idempotent


def test_patch_set_context_manager_restores_on_error() -> None:
    o = types.SimpleNamespace(a=1)
    with pytest.raises(RuntimeError), PatchSet() as p:
        p.setattr(o, "a", 2)
        raise RuntimeError
    assert o.a == 1


def test_sdpa_chunk_uninstall_restores_every_rebound_module(monkeypatch) -> None:
    orig = lambda *a, **k: "stock"  # noqa: E731
    base = types.ModuleType("mlx_vlm.models.base")
    base.scaled_dot_product_attention = orig
    user = types.ModuleType("mlx_vlm.models.fake_user")
    user.scaled_dot_product_attention = orig
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.base", base)
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.fake_user", user)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.base", None)
    monkeypatch.setitem(sdpa_chunk._STATE, "force_device", True)
    monkeypatch.setitem(sdpa_chunk._STATE, "installed", False)
    from yunshu_engine import settings

    monkeypatch.setattr(settings, "get_bool", lambda name, *a, **k: True)
    assert sdpa_chunk.install()
    assert base.scaled_dot_product_attention is not orig
    assert user.scaled_dot_product_attention is base.scaled_dot_product_attention
    sdpa_chunk.uninstall()
    assert base.scaled_dot_product_attention is orig
    assert user.scaled_dot_product_attention is orig
    assert sdpa_chunk._STATE["installed"] is False
