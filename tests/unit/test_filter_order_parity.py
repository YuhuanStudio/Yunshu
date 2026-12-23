"""The two filter routes keep the same tokens with the same values (B-141).

A lone row filters the whole distribution (``filter_logprobs``); more than eight draws at once take the 1024
candidate shortcut (``candidate_rows``). The same settings must give the same distribution on both.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from yunshu_engine.keyed_sampling import candidate_rows, filter_logprobs  # noqa: E402

VOCAB = 4096


@pytest.mark.parametrize("scale", [1.0, 3.0, 8.0])
def test_the_candidate_shortcut_is_the_dense_filter(scale):
    mx.set_default_device(mx.cpu)
    rng = np.random.default_rng(int(scale * 10))
    logits = mx.array(rng.standard_normal((3, VOCAB)).astype(np.float32) * scale)
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    used = 0
    for top_p, top_k, min_p, temperature in itertools.product(
        [1.0, 0.95, 0.5, 0.05], [0, 1, 20, 1024], [0.0, 0.02, 0.3], [0.7, 1.0]
    ):
        params = SimpleNamespace(
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            temperature=temperature,
            typical_p=1.0,
        )
        got = candidate_rows(logprobs, params)
        if got is None:
            continue
        used += 1
        ids, scaled = got
        dense = np.array(filter_logprobs(logprobs, params))
        ids, scaled = np.array(ids), np.array(scaled)
        for row in range(dense.shape[0]):
            kept = set(np.flatnonzero(np.isfinite(dense[row])))
            short = {
                int(i)
                for i, v in zip(ids[row], scaled[row], strict=True)
                if np.isfinite(v)
            }
            assert kept == short, (top_p, top_k, min_p, temperature)
            np.testing.assert_allclose(
                scaled[row][np.isfinite(scaled[row])],
                dense[row][ids[row][np.isfinite(scaled[row])]],
                rtol=1e-5,
                atol=1e-5,
            )
    assert used > 20, "the shortcut was hardly taken: the check measures nothing"
