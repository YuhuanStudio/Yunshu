"""SPEC-31 single-op device checks: the program texts and the numpy references agree on shapes (no device)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "python"))
spec = importlib.util.spec_from_file_location(
    "s31_micro", ROOT / "scripts/research/s31_micro.py"
)
m = importlib.util.module_from_spec(spec)
sys.modules["s31_micro"] = m
spec.loader.exec_module(m)


@pytest.mark.parametrize(
    "test", ["scores", "scores_outlier", "ctx", "ctx_outlier", "rope"]
)
def test_program_inputs_and_reference_shapes_agree(test):
    mil, blob, ins, out = m.program(test)
    xs = m.inputs(test, np.random.default_rng(0))
    assert [x.shape for x in xs] == [tuple(s) for s in ins]
    assert m.reference(test, xs).shape == tuple(out)
    assert "matmul" in mil and "concat" not in mil


def test_scores_reference_is_the_per_head_dot_product():
    rng = np.random.default_rng(1)
    q, k = rng.normal(size=(m.QC, m.T)), rng.normal(size=(m.QC, m.T))
    got = m.reference("scores", [q, k]).reshape(m.NH, m.T, m.T)
    h = 3
    assert np.allclose(
        got[h], q[h * m.HD : (h + 1) * m.HD].T @ k[h * m.HD : (h + 1) * m.HD], atol=1e-4
    )
