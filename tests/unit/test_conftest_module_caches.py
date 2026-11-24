"""The autouse ``_clear_module_caches`` fixture: a cache one test fills is empty for the next (same file, definition order)."""

from __future__ import annotations

from yunshu_gateway import stored_responses
from yunshu_gateway.server_tools import search


def test_a_fills_the_process_global_caches():
    stored_responses._response_store["resp_leak_probe"] = {"id": "resp_leak_probe"}
    search._search_cache[("leak-probe",)] = (0.0, "q", [])
    assert stored_responses._response_store and search._search_cache


def test_b_finds_them_empty():
    assert "resp_leak_probe" not in stored_responses._response_store
    assert ("leak-probe",) not in search._search_cache
