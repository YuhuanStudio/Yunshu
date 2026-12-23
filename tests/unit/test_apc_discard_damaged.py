"""The store's side of a damaged file found by the read-ahead: real store, real chunk files."""

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine import apc_chunks  # noqa: E402
from yunshu_engine.apc import disk_budget  # noqa: E402
from yunshu_engine.apc_manager import SpillDiskStore  # noqa: E402


def _store(tmp_path):
    store = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    store.attach_budget(
        disk_budget.DiskBudget(
            tmp_path, cap_bytes=0, reserve_pct=0.0, reserve_min_bytes=0
        )
    )
    store.enable_chunks()
    return store


def _damaged_chunk(store):
    path = apc_chunks.chunk_path(store.dir, "0" * 32)
    apc_chunks.write_safetensors(path, {})
    apc_chunks._VERIFIED.clear()
    return path, apc_chunks.damaged(path)


def test_the_store_deletes_the_damaged_file_it_was_shown(tmp_path):
    store = _store(tmp_path)
    path, seen = _damaged_chunk(store)
    store.discard_damaged(path, seen)
    assert not path.exists()


def test_the_store_keeps_a_file_written_since(tmp_path):
    store = _store(tmp_path)
    path, seen = _damaged_chunk(store)
    apc_chunks.write_safetensors(path, {})  # rewritten: another file
    store.discard_damaged(path, seen)
    assert path.exists()
