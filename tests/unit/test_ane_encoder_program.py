import numpy as np

from yunshu_engine.ane.encoder_program import (
    LayerWeights,
    encoder_program,
    reference_layer,
)


def _lw(rng, c=32, f=64):
    r = lambda *s: rng.normal(0, 0.1, s).astype(np.float32)  # noqa: E731
    return LayerWeights(
        np.ones(c), np.zeros(c), r(c, c), r(c), r(c, c), None, r(c, c), r(c), r(c, c), r(c),
        np.ones(c), np.zeros(c), r(f, c), r(f), r(c, f), r(c),
    )  # fmt: skip


def test_program_text_and_reference():
    rng = np.random.default_rng(0)
    lw = _lw(rng)
    for pre in (True, False):
        mil, blob = encoder_program(
            [lw], 16, 4, pre_ln=pre, final_ln=(lw.ln1_g, lw.ln1_b)
        )
        assert (
            "softmax" in mil
            and "tanh" in mil
            and "concat" not in mil
            and " gelu" not in mil
        )
        assert len(blob) > 1000
        y = reference_layer(
            rng.normal(size=(16, 32)).astype(np.float32), lw, 4, pre_ln=pre, eps=1e-5
        )
        assert np.isfinite(y).all()
