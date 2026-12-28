"""A previous model's freed Metal buffers leave the allocator when the shared cleanup runs."""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.metal_cleanup import metal_numbers, release_metal_state  # noqa: E402

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not mx.metal.is_available(), reason="allocator cache counters require Metal"
    ),
]
_LEFTOVER: list = []


def test_the_cleanup_releases_memory_left_by_an_earlier_case():
    import mlx.core as mx

    # Engine loads can disable the allocator cache. This regression explicitly
    # exercises a cached leftover, independent of a previous file's cache limit.
    with mx.stream(mx.gpu):
        previous = mx.set_cache_limit(128 << 20)
        try:
            _check_cleanup_releases_cached_memory(mx)
        finally:
            mx.set_cache_limit(previous)


def _check_cleanup_releases_cached_memory(mx):
    # 64 MiB float32, kept alive by this module
    _LEFTOVER.append(mx.ones((1024, 1024, 16)))
    mx.eval(_LEFTOVER[-1])
    # freed, but MLX keeps the buffer in its cache once the stream has finished with it
    _LEFTOVER.clear()
    mx.synchronize()
    cached = mx.get_cache_memory()
    assert cached >= 32 << 20, metal_numbers()
    release_metal_state()
    assert mx.get_cache_memory() < cached // 2, metal_numbers()
