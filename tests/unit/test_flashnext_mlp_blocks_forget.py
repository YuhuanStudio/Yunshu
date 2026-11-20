"""A stopped engine must not stay alive through the Flash-Next MLP-block table (HWV-4: 49 GiB held after engine.stop())."""

import gc
import weakref
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")


def test_forget_drops_the_language_model_from_the_table(monkeypatch):
    from yunshu_engine.arch.qwen4 import flashnext

    class LM:
        pass

    lm = LM()
    model = SimpleNamespace(language_model=lm)
    monkeypatch.setattr(flashnext, "_MLP_BLOCKS", {})
    flashnext._MLP_BLOCKS[id(lm)] = (lm, [])
    other = LM()
    flashnext._MLP_BLOCKS[id(other)] = (other, [])
    ref = weakref.ref(lm)
    flashnext.forget_mlp_blocks(model)
    assert list(flashnext._MLP_BLOCKS) == [id(other)]
    del lm, model
    gc.collect()
    assert ref() is None
