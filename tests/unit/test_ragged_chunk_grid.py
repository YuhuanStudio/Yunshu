"""The chunk count NC is a Metal template argument: it must not change every 512 decoded keys, and the bucketed grid keeps the exact grid's bits."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.kernels import ragged_attention as ra  # noqa: E402


def test_the_template_chunk_count_takes_log_many_values_over_a_long_context():
    values = {ra.chunk_grid(n) for n in range(1, 131073)}
    # not 256 distinct specializations
    assert values == {1, 2, 4, 8, 16, 32, 64, 128, 256}
    assert all(ra.chunk_grid(n) * ra.CHUNK >= n for n in range(1, 8192, 37))


@pytest.mark.skipif(not mx.metal.is_available(), reason="the ragged kernels are Metal")
@pytest.mark.parametrize(("D", "impl"), [(256, "key_parallel"), (128, "per_head")])
@pytest.mark.parametrize("wl", [True, False])
def test_a_bucketed_chunk_grid_gives_the_exact_grids_bits(monkeypatch, D, impl, wl):
    B, H, HKV, T, CAP = 3, 8, 2, 1, 2048
    mx.random.seed(3)
    keys = mx.random.normal((B, HKV, CAP, D)).astype(mx.bfloat16)
    values = mx.random.normal((B, HKV, CAP, D)).astype(mx.bfloat16)
    q = mx.random.normal((B, H, T, D)).astype(mx.bfloat16)
    for lens in ([515, 300, 1100], [1025, 1030, 1500], [513, 512, 700]):
        n = max(lens)
        kw = {"row_lengths": lens} if wl and impl == "key_parallel" else {}

        def run():
            out = ra._attend(
                q,
                keys,
                values,
                mx.array(lens, dtype=mx.int32),
                0.0625,
                max_length=n,
                impl=impl,
                **kw,
            )
            mx.eval(out)
            return out

        got = run()
        monkeypatch.setattr(ra, "chunk_grid", lambda m: max(1, -(-m // ra.CHUNK)))
        exact = run()
        monkeypatch.undo()
        assert bool(mx.array_equal(got, exact)), (lens, impl, wl)
