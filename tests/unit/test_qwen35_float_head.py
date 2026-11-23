"""_float_head decides whether an unquantized LM head needs the per-row loop; a lost `nn` import made it raise
NameError on every call (two lint fixes removed both imports on 11-23) and no test noticed."""

import pytest

mx = pytest.importorskip("mlx.core")


def test_float_head_recognises_plain_linear_and_embedding_heads():
    import mlx.nn as nn

    from yunshu_engine.arch.qwen35.forward import _float_head

    assert _float_head(nn.Linear(4, 4)) is True
    assert _float_head(nn.Embedding(8, 4)) is True
    assert _float_head(nn.QuantizedLinear(64, 64)) is False
