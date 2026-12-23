"""FileStore: the quota check, list and list_batches do not re-walk or re-parse every file per call."""

import json
import os
import time
from pathlib import Path

import pytest

from yunshu_gateway import files_store
from yunshu_gateway.files_store import FileStore


@pytest.mark.parametrize("n", [20, 80, 320])
def test_put_with_a_quota_does_not_stat_every_blob(tmp_path, monkeypatch, n):
    s = FileStore(tmp_path, 10**6)
    s.max_total_bytes = 10**9
    for i in range(n):
        s.put(b"x" * 10, f"f{i}.txt")
    stats = []
    real = Path.stat

    def counting(self, *a, **k):
        stats.append(self)
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "stat", counting)
    for i in range(5):
        s.put(b"y" * 10, f"g{i}.txt")
    assert len(stats) <= 10  # old: 2 * n stats per put
    assert s.total_bytes() == 10 * n + 50
    fid = s.list()[0]["id"]
    s.delete(fid)
    assert s.total_bytes() == 10 * n + 40


def _age(root):
    """Records younger than the timestamp granularity are deliberately not cached."""
    old = time.time() - 3600
    for f in root.rglob("*.json"):
        os.utime(f, (old, old))


@pytest.mark.parametrize("n", [20, 80, 320])
def test_list_and_batches_parse_each_file_once(tmp_path, monkeypatch, n):
    s = FileStore(tmp_path, 10**6)
    for i in range(n):
        s.put(b"x", f"f{i}.txt")
        s.save_batch(
            {
                "id": f"batch_{i:024x}",
                "api": "openai",
                "created_at": i,
                "status": "completed",
            }
        )
    _age(tmp_path)
    s.list()
    s.list_batches("openai")
    parsed = []
    real = json.loads
    monkeypatch.setattr(
        files_store.json, "loads", lambda *a, **k: parsed.append(1) or real(*a, **k)
    )
    for _ in range(3):
        assert len(s.list()) == n
        assert (
            len(s.list_batches("openai")) == n and len(s.list_batches("anthropic")) == 0
        )
    assert parsed == []  # old: 3 * 3 * n
    s.update_batch(f"batch_{0:024x}", status="cancelled")
    assert [r["status"] for r in s.list_batches("openai")].count("cancelled") == 1


def test_a_same_size_rewrite_is_never_served_stale(tmp_path):
    s = FileStore(tmp_path, 10**6)
    bid = f"batch_{0:024x}"
    s.save_batch(
        {"id": bid, "api": "openai", "created_at": 1, "status": "in_progress", "n": 1}
    )
    assert s.list_batches("openai")[0]["n"] == 1
    # same length, same tick
    s.save_batch(
        {"id": bid, "api": "openai", "created_at": 1, "status": "in_progress", "n": 2}
    )
    assert s.list_batches("openai")[0]["n"] == 2
    _age(tmp_path)
    assert s.list_batches("openai")[0]["n"] == 2  # now cached
    f = next((tmp_path / "batches").glob("*.json"))
    m = f.stat().st_mtime_ns
    # in-place rewrite, same size
    f.write_text(f.read_text().replace('"n": 2', '"n": 3'))
    os.utime(f, ns=(m, m))  # mtime put back: only the ctime shows the change
    assert s.list_batches("openai")[0]["n"] == 3


def test_upload_quota_includes_batch_files(tmp_path):
    from yunshu_gateway.files_store import FileStoreError

    s = FileStore(tmp_path, 1000)
    s.max_total_bytes = 10
    s.write_batch_input("batch_000000000000000000000001", b"12345678")
    with pytest.raises(FileStoreError):
        s.put(b"123", "upload")
