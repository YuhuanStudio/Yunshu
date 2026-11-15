"""The decode step probe's variants produce the same tokens (CPU, tiny llama) and its summary is a median."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import text_step_probe as probe  # noqa: E402

from tests.unit.test_round_driver_textlm import tiny_model  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def test_the_three_variants_decode_the_same_tokens():
    model = tiny_model()
    ids = probe.prompt_ids(24, 64)
    got = {
        v: probe.measure(v, model, ids, 8)[0]
        for v in probe.VARIANTS
        if not v.startswith("dense")
    }
    assert len(got["stock"]) == 8
    assert got["stock"] == got["stockvlm"] == got["driver"]
    assert got["stockban"] == got["driverban"]


def test_summary_is_the_median_per_ctx_and_variant():
    rows = [dict(ctx=1, variant="stock", tps=t) for t in (10.0, 30.0, 20.0)] + [
        dict(ctx=1, variant="driver", tps=5.0)
    ]
    assert probe.summarize(rows) == {(1, "driver"): 5.0, (1, "stock"): 20.0}


def test_step_split_reports_host_and_gpu_time_per_step():
    model = tiny_model()
    ids = probe.prompt_ids(24, 64)
    for dense in (False, True):
        build, run = probe.step_split(model, ids, 8, dense)
        assert build > 0 and run >= 0


def test_the_dense_variants_run_a_dense_batch_and_decode_the_requested_tokens():
    from tests.unit.test_round_driver_dense import tiny_dense

    model = tiny_dense()
    ids = probe.prompt_ids(24, 64)
    for variant in ("dense", "denseban"):
        toks, secs = probe.measure(variant, model, ids, 8)
        assert len(toks) == 8 and secs > 0
