"""FileStore: the quota check, list and list_batches do not re-walk or re-parse every file per call."""

import json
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
