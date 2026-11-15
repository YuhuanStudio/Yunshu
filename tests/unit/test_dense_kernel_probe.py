"""The D = 128 row-invariance probe's comparison logic (CPU, reference attention)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import dense_kernel_probe as probe  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def reference_attend(q, k, v, lens, slots):
    ks = mx.take(k, slots, axis=0)
    vs = mx.take(v, slots, axis=0)
    cap = ks.shape[2]
    mask = mx.arange(cap)[None, None, None, :] < lens[:, None, None, None]
    return mx.fast.scaled_dot_product_attention(q, ks, vs, scale=128**-0.5, mask=mask)


def test_a_row_invariant_attention_passes_and_a_row_dependent_one_fails():
    ok = probe.row_invariant(reference_attend, 4, [10, 40, 25, 63], 8, 2, 128, 64)
    assert ok == [True] * 4

    def leaky(q, k, v, lens, slots):
        out = reference_attend(q, k, v, lens, slots)
        # every row sees how many rows share the call: not row-invariant
        return out + 1e-2 * float(q.shape[0])

    assert probe.row_invariant(leaky, 4, [10, 40, 25, 63], 8, 2, 128, 64) != [True] * 4


def test_rope_with_a_vector_of_offsets_equals_each_row_alone():
    assert probe.rope_invariant(4, 8, 128) == [True] * 4


def test_float16_ragged_attention_takes_the_per_head_float16_kernels(monkeypatch):
    """Qwen2.5-7B-4bit runs fp16 activations: the per-head partial and the merge must be the float16 variants (the
    bf16-only check refused it with 'bf16 queries')."""
    from yunshu_engine.kernels import ragged_attention as ra

    seen = []

    def fake_kernel(name):
        def call(*, inputs, output_shapes, output_dtypes, **_kw):
            seen.append((name, tuple(output_dtypes)))
            return [
                mx.zeros(s, d)
                for s, d in zip(output_shapes, output_dtypes, strict=True)
            ]

        return call

    monkeypatch.setattr(ra, "_kernel", fake_kernel)
    q = mx.zeros((2, 4, 1, 128), mx.float16)
    k = mx.zeros((2, 2, 64, 128), mx.float16)
    out = ra.ragged_decode_attention(
        q,
        k,
        k,
        mx.array([5, 9], dtype=mx.int32),
        128**-0.5,
        max_length=9,
        impl="per_head",
    )
    assert out.dtype == mx.float16
    assert [n for n, _ in seen] == ["partial_f16", "merge_f16"]
    assert seen[-1][1] == (mx.float16,)


def test_float16_is_refused_off_the_per_head_path():
    from yunshu_engine.kernels import ragged_attention as ra

    q = mx.zeros((1, 24, 1, 256), mx.float16)
    k = mx.zeros((1, 4, 64, 256), mx.float16)
    with pytest.raises(ValueError, match="per_head"):
        ra.ragged_decode_attention(q, k, k, mx.array([5], dtype=mx.int32), 0.0625)
