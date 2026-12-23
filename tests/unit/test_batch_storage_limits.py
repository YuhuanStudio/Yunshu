"""Batch files live in the file store too: they respect its limits and do not stay for ever."""

from __future__ import annotations

import time

import pytest

from yunshu_gateway.files_store import FileStore, FileStoreError, StoreFullError

BID = "batch_" + "a" * 24


def test_batch_input_counts_against_the_store_limit(tmp_path):
    store = FileStore(tmp_path, 1 << 20, None)
    store.max_total_bytes = 100
    store.write_batch_input(BID, b"x" * 60)
    with pytest.raises(FileStoreError) as e:
        store.write_batch_input("batch_" + "b" * 24, b"x" * 60)
    assert e.value.status == 413


def test_batch_input_keeps_the_disk_reserve(tmp_path, monkeypatch):
    store = FileStore(tmp_path, 1 << 20, None)
    monkeypatch.setattr(store, "_below_reserve", lambda n: True)
    with pytest.raises(StoreFullError):
        store.write_batch_input(BID, b"x")
    assert not store.batch_file(BID, "in").exists()


def test_ended_batches_expire_with_the_files(tmp_path):
    store = FileStore(tmp_path, 1 << 20, 1.0)
    old = time.time() - 3 * 86400
    for name, status, stamp in (
        (BID, "completed", old),
        ("batch_" + "b" * 24, "in_progress", old),
        ("batch_" + "c" * 24, "completed", time.time()),
    ):
        store.save_batch(
            {"id": name, "status": status, "created_at": stamp, "completed_at": stamp}
        )
        store.write_batch_input(name, b"{}\n")
    store.gc()
    assert store.load_batch(BID) is None and not store.batch_file(BID, "in").exists()
    assert store.load_batch("batch_" + "b" * 24) and store.load_batch(
        "batch_" + "c" * 24
    )
