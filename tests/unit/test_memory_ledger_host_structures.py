"""Every bounded in-memory structure of the gateway is visible in the memory ledger with its bound."""

import asyncio

from yunshu_gateway import memory_ledger as ledger
from yunshu_gateway import stored_responses
from yunshu_gateway.response_cache import ResponseCache


def _by_name():
    return {r["name"]: r for r in ledger.host_structures()}


def test_stored_responses_are_counted_with_their_bound():
    stored_responses.clear_stored_responses()
    for i in range(7):
        stored_responses.store_response(f"resp_{i}", {"id": i})
    row = _by_name()["stored_responses"]
    assert (
        row["entries"] == 7
        and row["max_entries"] == stored_responses.RESPONSE_STORE_MAX
    )
    assert row["max_bytes"] == 256 * 1024 * 1024 and 0 < row["bytes"] < 1024


def test_response_cache_reports_bytes_and_a_rebuilt_cache_replaces_the_probe(
    monkeypatch,
):
    monkeypatch.setenv("YUNSHU_RESPONSE_CACHE", "1")
    cache = ResponseCache(max_entries=8, max_memory_bytes=4096)
    asyncio.run(cache.put("k", {"text": "x" * 100}))
    row = _by_name()["response_cache"]
    assert (
        row["entries"] == len(cache._entries)
        and row["bytes"] == cache._total_memory
        and row["max_bytes"] == 4096
    )
    other = ResponseCache(max_entries=2)
    assert _by_name()["response_cache"]["max_entries"] == 2
    del other


def test_a_failing_probe_does_not_break_the_ledger():
    def boom():
        raise RuntimeError

    ledger.register_host_structure("zz_boom", boom)
    assert "zz_boom" not in _by_name()
    ledger._HOST_STRUCTURES.pop("zz_boom")


def test_collect_carries_the_structures():
    ledger.register_host_structure(
        "zz_probe",
        lambda: {"entries": 1, "max_entries": 2, "bytes": None, "max_bytes": None},
    )
    try:
        assert any(
            r["name"] == "zz_probe"
            for r in ledger.collect(None, None)["host_structures"]
        )
    finally:
        ledger._HOST_STRUCTURES.pop("zz_probe")
