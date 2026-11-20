"""Batched reads through Metal fast resource loading land the file's bytes in CPU memory (the fast reader of streamed experts)."""

import ctypes

import numpy as np
import pytest

from yunshu_engine import estream_io

pytestmark = pytest.mark.skipif(
    not estream_io.available(),
    reason="Metal fast resource loading is not available here",
)


def _file(tmp_path, n=8 << 20):
    data = np.random.RandomState(4).randint(0, 256, n, dtype=np.uint8)
    p = tmp_path / "f.bin"
    p.write_bytes(data.tobytes())
    return str(p), data


def test_reads_equal_the_file_bytes_at_aligned_offsets(tmp_path):
    path, data = _file(tmp_path)
    h = estream_io.open_file(path)
    bufs = [np.zeros(1 << 20, np.uint8) for _ in range(4)]
    offs = [0, 1 << 20, 3 << 20, 6 << 20]
    estream_io.read([h] * 4, offs, [1 << 20] * 4, [b.ctypes.data for b in bufs])
    for b, o in zip(bufs, offs, strict=True):
        assert np.array_equal(b, data[o : o + (1 << 20)])


def test_reads_into_one_arena_like_allocation_in_place(tmp_path):
    path, data = _file(tmp_path)
    h = estream_io.open_file(path)
    arena = np.zeros(4 * (256 << 10), np.uint8)
    base = arena.ctypes.data
    slot = 256 << 10
    estream_io.read(
        [h, h], [5 << 20, 1 << 20], [slot, slot], [base + 2 * slot, base + 0 * slot]
    )
    assert np.array_equal(arena[2 * slot : 3 * slot], data[5 << 20 : (5 << 20) + slot])
    assert np.array_equal(arena[0:slot], data[1 << 20 : (1 << 20) + slot])
    assert (
        not arena[slot : 2 * slot].any() and not arena[3 * slot :].any()
    )  # neighbours untouched


def test_unaligned_offsets_and_sizes(tmp_path):
    """The offsets of the original safetensors shards are not page aligned (3798 mod 4096 on GLM): the loader must return the
    exact bytes or fail loudly, never shifted data."""
    path, data = _file(tmp_path)
    h = estream_io.open_file(path)
    for off, size in ((3798, 2 << 20), (4096 + 17, 300_000), (123, 4096)):
        buf = np.zeros(size, np.uint8)
        try:
            estream_io.read([h], [off], [size], [buf.ctypes.data])
        except OSError:
            continue  # refused: the caller widens the read (pread path) or uses the pack
        assert np.array_equal(buf, data[off : off + size]), (off, size)


def test_a_bad_handle_raises(tmp_path):
    buf = np.zeros(4096, np.uint8)
    with pytest.raises(OSError):
        estream_io.read([9999], [0], [4096], [buf.ctypes.data])
    assert ctypes is not None
