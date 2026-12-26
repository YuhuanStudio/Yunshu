"""Gemma 3 keeps its prefix cache (B-224: ``cached_tokens`` stayed 0 while its sliding-window layers built the text library's
ring cache, which cannot be snapshotted). Served through mlx-vlm it builds mlx-vlm's, which can."""

from __future__ import annotations

import json

import pytest

from tests.support.fixed_host import fixed_host

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support.text_family_sweep_support import write_tiny  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def test_the_prefix_cache_admits_gemma3_as_the_engine_loads_it(tmp_path, monkeypatch):
    from mlx_vlm.models.cache import RotatingKVCache

    from yunshu_engine.apc_manager import prefix_cache_refusal
    from yunshu_engine.arch import registry
    from yunshu_engine.engine import Engine
    from yunshu_engine.kernels import scope

    out = tmp_path / "gemma3_text"
    why = write_tiny("gemma3_text", out)
    assert why is None, why
    config = json.loads((out / "config.json").read_text())
    eng = Engine(str(out))
    eng._estream_resident = 0.0
    eng._text_only = True
    eng._has_vision = False
    with (
        scope.family_scope(registry.load_hooks(config).family),
        fixed_host(monkeypatch),  # SPEC-116: the load asks the ledger about the host
    ):
        model = eng._load_vision_model(out)
    lm = model.language_model
    caches = lm.make_cache()
    assert any(type(c) is RotatingKVCache for c in caches), [type(c) for c in caches]
    assert prefix_cache_refusal(lm) is None
