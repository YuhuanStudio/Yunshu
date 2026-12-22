"""The batched chunked rebuild (SPEC-58b) puts every chunk, the tail and the zero padding in place, whatever the eval budget."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def save_chunk(mx, path, arrays) -> None:
    """mx.save_safetensors appends ".safetensors" to a path with another suffix: save under a temporary name, then rename."""
    tmp = path.with_name(path.name + ".tmp")
    mx.save_safetensors(str(tmp), arrays)
    path.unlink(missing_ok=True)
    tmp.with_name(tmp.name + ".safetensors").rename(path)


def test_chunked_arrays_identical(tmp_path):
    from yunshu_engine import apc_chunks
    from yunshu_engine.apc_manager import SpillDiskStore

    rng = np.random.default_rng(0)
    store = SpillDiskStore(tmp_path / "root", namespace="ns", num_workers=1)
    cdir = store.dir
    chunk, tail_n, nchunks = 8, 3, 4
    names = {"c0_t0": (1, 2, 1, 4), "c0_t3": (1, 1)}
    axes = {"c0_t0": 2, "c0_t3": 1}
    chunks = []
    ids = []
    for c in range(nchunks):
        part = {}
        for n, shp in names.items():
            s = list(shp)
            s[axes[n]] = chunk
            part[n] = mx.array(rng.standard_normal(s).astype(np.float32))
        cid = f"{c:032x}"
        save_chunk(mx, apc_chunks.chunk_path(cdir, cid), part)
        chunks.append(part)
        ids.append(cid)
    n = nchunks * chunk + tail_n
    tail = {}
    for k, shp in names.items():
        s = list(shp)
        s[axes[k]] = tail_n
        tail[k] = mx.array(rng.standard_normal(s).astype(np.float32))
    entries = {
        k: {
            "dtype": "F32",
            "shape": [*s[: axes[k]], n, *s[axes[k] + 1 :]],
            "data_offsets": [0, 0],
        }
        for k, s in names.items()
    }
    arrays = dict(tail)
    out = store._chunked_arrays(
        tmp_path / "x",
        entries,
        arrays,
        {"ids": ids, "axes": axes, "n": n},
        {},
        min_capacity=n + 5,
    )
    assert out is not None
    for k in names:
        ax = axes[k]
        want = mx.concatenate([p[k] for p in chunks] + [tail[k]], axis=ax)
        got = arrays[k]
        assert got.shape[ax] >= n + 5
        idx = [slice(None)] * got.ndim
        idx[ax] = slice(0, n)
        assert bool(mx.array_equal(got[tuple(idx)], want).item())
        idx[ax] = slice(n, None)
        assert not bool(mx.any(got[tuple(idx)] != 0).item())
