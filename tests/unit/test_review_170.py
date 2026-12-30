"""What the per-instance bindings of SPEC-170 must not change for those who hold the same objects."""

from __future__ import annotations

import asyncio
import gc
import weakref

import pytest

from yunshu_engine.kernels import install_registry, scope


@pytest.fixture(autouse=True)
def clean():
    install_registry.restore_all()
    scope.reset()
    yield
    install_registry.restore_all()
    scope.reset()


def test_an_engine_whose_load_fails_leaves_no_switches_and_is_not_kept():
    from yunshu_engine.engine import Engine
    from yunshu_engine.kernels import gdn_prefill  # noqa: F401 - binds its switches

    class Failing(Engine):
        def _load_impl(self):
            # as the real load does once it has read the config
            self._kernel_scope.configure("qwen35")
            scope.set_state("qwen35", chunked=False)
            raise RuntimeError("the weights would not load")

    def attempt():
        engine = Failing("/models/test")
        with pytest.raises(RuntimeError, match="would not load"):
            asyncio.run(engine.start())
        return weakref.ref(engine)

    refs = [attempt() for _ in range(2)]
    gc.collect()
    assert scope._STATE == {}, list(scope._STATE)
    assert [r() for r in refs] == [None, None]
