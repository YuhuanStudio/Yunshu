"""Calibration changes summation order, with fp32 precision measured against fp64."""

import sys
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from kldcap import qhooks, qneutral  # noqa: E402

from yunshu_verify import quality  # noqa: E402


@pytest.mark.parametrize("width", [64, 128, 256, 2560, 4096, 6144, 257])
@pytest.mark.parametrize("split", [2, 4, 8])
@pytest.mark.parametrize("backend", ["numpy", "mlx"])
def test_split_norm_keeps_fp32_error_against_fp64(width, split, backend):
    rng = np.random.default_rng(203 + width)
    x = (rng.normal(size=(17, width)) * rng.lognormal(0, 1, (17, 1))).astype(np.float32)
    weight = rng.normal(1, 0.1, width).astype(np.float32)
    exact = x.astype(np.float64)
    exact = (
        exact / np.sqrt(np.mean(exact * exact, axis=-1, keepdims=True) + 1e-6) * weight
    )
    got = (
        qneutral.rms_norm(x, weight, 1e-6, split, xp=np)
        if backend == "numpy"
        else np.array(
            qneutral.rms_norm(mx.array(x), mx.array(weight), 1e-6, split, xp=mx)
        )
    )
    assert got.dtype == np.float32
    assert np.max(np.abs(got - exact)) < 8 * np.finfo(np.float32).eps * np.max(
        np.abs(exact)
    )
    # Small rounding error, compared with losing the precision of the reduction.
    low = x.astype(np.float16)
    low = low / np.sqrt(np.mean(low * low, axis=-1, keepdims=True) + 1e-6) * weight
    assert (
        np.sqrt(np.mean((got - exact) ** 2))
        < np.sqrt(np.mean((low - exact) ** 2)) / 100
    )


def test_three_orders_really_change_fp32_sums():
    rng = np.random.default_rng(203)
    x = rng.normal(size=(100, 6144)).astype(np.float32)
    answers = [qneutral.mean_square(x, split, xp=np) for split in (2, 4, 8)]
    assert all(np.any(a != b) for i, a in enumerate(answers) for b in answers[i + 1 :])
    exact = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    assert all(np.max(abs(a - exact)) < 3e-6 for a in answers)


@pytest.mark.parametrize("split", [2, 4, 8])
def test_mode_reaches_served_dense_and_qwen4_grouped_norms(monkeypatch, split):
    import mlx.nn as nn

    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    ql = qwen4_first_module("language")
    assert ql is not None
    # Restore process-wide hook targets after each test.
    monkeypatch.setattr(mx.fast, "rms_norm", mx.fast.rms_norm)
    monkeypatch.setattr(ql, "_qwen4_rms_norm", ql._qwen4_rms_norm)
    calls = Counter()

    class Recorder:
        def note(self, name, n=1):
            calls[name] += n

    qhooks.apply_mode(f"n-rms={split}", Recorder())
    rng = np.random.default_rng(203)
    for rows in (1, 4, 8):  # decode, concurrent rows, speculative verify
        raw = rng.normal(size=(rows, 256)).astype(np.float32)
        for dtype in (mx.float32, mx.bfloat16, mx.float16):
            x = mx.array(raw).astype(dtype)
            dense = nn.RMSNorm(256, eps=1e-6)
            grouped = ql.Qwen4ExpRMSNorm(256, eps=1e-6, group_size=128)
            for norm in (dense, grouped):
                y = norm(x)
                assert y.dtype == dtype and y.shape == x.shape
                arr = np.array(x.astype(mx.float32)).astype(np.float64)
                shaped = arr.reshape(rows, -1, 128) if norm is grouped else arr
                ref = shaped / np.sqrt(
                    np.mean(shaped**2, axis=-1, keepdims=True) + 1e-6
                )
                # initialized dense weight=1, Qwen4's zero-centered weight=0
                assert np.max(
                    abs(np.array(y.astype(mx.float32)) - ref.reshape(arr.shape))
                ) < (2e-6 if dtype == mx.float32 else 0.016)
    assert calls[f"neutral_rms{split}_width256"] >= 9
    assert calls[f"neutral_rms{split}_width128"] >= 9
    assert [n[0] for n in quality.chosen_neutral("")] == ["n-rms2", "n-rms4", "n-rms8"]
