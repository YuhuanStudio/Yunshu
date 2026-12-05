"""The Responses store is bounded in bytes as well as entries; an evicted id is the spec's not-found error."""

import pytest

from yunshu_gateway import memory_ledger as ledger
from yunshu_gateway import stored_responses as sr
from yunshu_gateway.responses_context import ContextError
from yunshu_gateway.wire import responses_dialect as rd


def _row():
    return {r["name"]: r for r in ledger.host_structures()}["stored_responses"]


@pytest.fixture(autouse=True)
def _clean():
    sr.clear_stored_responses()
    yield
    sr.clear_stored_responses()


def _big(n):
    return {"_input_messages": [{"role": "user", "content": "x" * n}]}


def test_byte_cap_evicts_least_recently_used_and_counts(monkeypatch):
    monkeypatch.setenv("YUNSHU_RESPONSES_STORE_MAX_BYTES", "10000")
    for i in range(4):
        sr.store_response(f"r{i}", _big(3000))
    assert sr.get_stored_response("r0") is None  # 4 x ~3 KB does not fit in 10 KB
    assert sr.get_stored_response("r3") is not None
    row = _row()
    assert (
        row["bytes"] <= 10000
        and row["max_bytes"] == 10000
        and row["evicted_by_bytes"] >= 1
    )


def test_recently_read_entry_survives(monkeypatch):
    monkeypatch.setenv("YUNSHU_RESPONSES_STORE_MAX_BYTES", "10000")
    sr.store_response("a", _big(3000))
    sr.store_response("b", _big(3000))
    sr.get_stored_response("a")
    sr.store_response("c", _big(3000))
    sr.store_response("d", _big(3000))
    assert (
        sr.get_stored_response("a") is not None and sr.get_stored_response("b") is None
    )


def test_newest_is_kept_even_above_cap_and_restore_replaces_size(monkeypatch):
    monkeypatch.setenv("YUNSHU_RESPONSES_STORE_MAX_BYTES", "1000")
    sr.store_response("only", _big(5000))
    assert sr.get_stored_response("only") is not None
    sr.store_response("only", _big(10))
    assert _row()["bytes"] < 200
    sr.delete_stored_response("only")
    assert _row()["bytes"] == 0


def test_zero_means_no_byte_cap(monkeypatch):
    monkeypatch.setenv("YUNSHU_RESPONSES_STORE_MAX_BYTES", "0")
    for i in range(5):
        sr.store_response(f"r{i}", _big(100_000))
    assert _row()["entries"] == 5 and _row()["max_bytes"] is None


def test_evicted_previous_response_id_is_404(monkeypatch):
    monkeypatch.setenv("YUNSHU_RESPONSES_STORE_MAX_BYTES", "10000")
    sr.store_response("old", _big(3000))
    for i in range(3):
        sr.store_response(f"n{i}", _big(3000))

    req = rd.ResponsesRequest(model="m", input="hi", previous_response_id="old")
    with pytest.raises(ContextError) as ei:
        rd.apply_previous_response_chain(req, [], None)
    assert ei.value.status == 404 and ei.value.code == "previous_response_not_found"
    assert "YUNSHU_RESPONSES_STORE_MAX_BYTES" in ei.value.message


def test_running_background_responses_are_never_evicted(monkeypatch):
    monkeypatch.setenv("YUNSHU_RESPONSES_STORE_MAX_BYTES", "10000")
    sr.store_response("job", {**_big(3000), "status": "queued"})
    sr.store_response("job2", {**_big(3000), "status": "in_progress"})
    for i in range(6):
        sr.store_response(f"done{i}", {**_big(3000), "status": "completed"})
    assert (
        sr.get_stored_response("job") is not None
        and sr.get_stored_response("job2") is not None
    )
    assert sr.get_stored_response("done5") is not None


def test_running_responses_survive_the_entry_cap(monkeypatch):
    monkeypatch.setattr(sr, "RESPONSE_STORE_MAX", 3)
    sr.store_response("job", {"status": "in_progress"})
    for i in range(5):
        sr.store_response(f"d{i}", {"status": "completed"})
    assert sr.get_stored_response("job") is not None
    assert sr.get_stored_response("d4") is not None
    assert _row()["entries"] == 3


def test_the_byte_cap_is_applied_live_and_registered_as_live():
    from yunshu_engine import settings

    assert settings.REGISTRY["YUNSHU_RESPONSES_STORE_MAX_BYTES"].applies == "live"
