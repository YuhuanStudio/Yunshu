"""Stored chat completions: save / get / list do not scan the directory or parse every file per call."""

import pytest

from yunshu_gateway.chat_store import ChatCompletionStore


def _comp(i):
    return {"id": f"chatcmpl-{i:06d}", "created": 1000 + i, "model": "m", "choices": []}


@pytest.mark.parametrize("n", [50, 200, 800])
def test_operations_per_call_are_constant(tmp_path, monkeypatch, n):
    store = ChatCompletionStore(tmp_path / str(n), max_items=10_000)
    scans, loads = [0], [0]
    real_scan, real_load = store._scan, store._load
    monkeypatch.setattr(
        store, "_scan", lambda: (scans.__setitem__(0, scans[0] + 1), real_scan())[1]
    )
    monkeypatch.setattr(
        store, "_load", lambda p: (loads.__setitem__(0, loads[0] + 1), real_load(p))[1]
    )
    for i in range(n):
        store.save(_comp(i), [{"role": "user", "content": "q"}], None)
    assert scans[0] <= 1  # old: one glob + sort per save
    loads[0] = 0
    probes = range(0, n, max(1, n // 20))
    for i in probes:
        assert store.get(f"chatcmpl-{i:06d}")["id"] == f"chatcmpl-{i:06d}"
    assert scans[0] <= 1 and loads[0] <= len(probes)
    loads[0] = 0
    page = store.list(limit=20, order="desc", after=None)
    assert len(page["data"]) == 20 and loads[0] <= 21  # old: parsed all n files
    assert page["data"][0]["id"] == f"chatcmpl-{n - 1:06d}" and page["has_more"]


def test_external_change_and_retention_are_seen(tmp_path):
    store = ChatCompletionStore(tmp_path, max_items=3)
    for i in range(5):
        store.save(_comp(i), [], None)
    assert [c["id"] for c in store.list(limit=10)["data"]] == [
        "chatcmpl-000002",
        "chatcmpl-000003",
        "chatcmpl-000004",
    ]
    # removed behind the store's back
    next(tmp_path.glob("*chatcmpl-000003.json")).unlink()
    assert [c["id"] for c in store.list(limit=10)["data"]] == [
        "chatcmpl-000002",
        "chatcmpl-000004",
    ]
    store.delete("chatcmpl-000002")
    assert [c["id"] for c in store.list(limit=10, after=None)["data"]] == [
        "chatcmpl-000004"
    ]
