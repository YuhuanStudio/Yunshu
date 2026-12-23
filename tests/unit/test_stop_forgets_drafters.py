"""Stopping an engine drops the kernel plans of its drafter heads too.

The Flash-Next fused kernels keep plans (which hold the expert weights) by module id; only the language model's were
dropped, so every reload kept the MTP head (0.44 GiB on Qwen4-35B) in Metal memory.
"""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine import module_cache
from yunshu_engine.engine import Engine
from yunshu_engine.round_driver import replay


def test_model_and_drafter_heads_are_forgotten():
    engine = Engine.__new__(Engine)
    model, drafter, head = SimpleNamespace(), SimpleNamespace(), SimpleNamespace()
    forgotten: list[object] = []
    engine._model = model
    engine._batch_runner = SimpleNamespace(drafter=drafter, head_drafter=head)
    engine._family_hooks = lambda: SimpleNamespace(forget=forgotten.append)
    replay._STORE.clear()  # what another test of this worker left behind is not this engine's
    replay._STORE[(module_cache.token(model), False, "k")] = SimpleNamespace(nbytes=1)
    engine._forget_modules()
    assert forgotten == [model, drafter, head]
    assert not replay._STORE

    forgotten.clear()
    engine._batch_runner = None
    engine._forget_modules()
    assert forgotten == [model]
