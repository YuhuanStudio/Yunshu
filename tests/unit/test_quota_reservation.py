"""tokens_per_day is held at admission (max_tokens) and settled when the request ends; routes without record_done count too."""

import pytest
from fastapi import HTTPException

from yunshu_engine.request_tracker import current_request_info
from yunshu_gateway import x_yunshu
from yunshu_gateway.security import key_store
from yunshu_gateway.security.principal import QuotaExceededError


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    s = key_store.configure(tmp_path / "keys.json")
    yield s
    key_store._store = None


def test_ledger_reserve_is_cut_to_the_room_and_blocks_the_next_request(store):
    rec, _ = store.create("t", quotas={"tokens_per_day": 1000})
    assert store.reserve(rec.id, 600) == 600
    assert store.reserve(rec.id, 600) == 400  # cut to what is left
    with pytest.raises(QuotaExceededError) as ei:
        store.reserve(rec.id, 1)  # concurrent requests can no longer overshoot
    assert ei.value.which == "tokens_per_day"
    store.unreserve(rec.id, 600)
    assert store.reserve(rec.id, 100) == 100


def test_a_key_without_a_token_quota_holds_nothing(store):
    rec, _ = store.create("t", quotas={"requests_per_day": 5})
    assert store.reserve(rec.id, 10**9) == 0
    assert store.reserve(None, 10) == 0


def _request_info(key_id):
    info = x_yunshu.RequestInfo("r", "POST", "/v1/chat/completions")
    info.scope_state = {"api_key_id": key_id}
    return info


def test_reserve_quota_holds_once_per_request_and_answers_429_when_full(store):
    rec, _ = store.create("t", quotas={"tokens_per_day": 500})
    info = _request_info(rec.id)
    tok = current_request_info.set(info)
    try:
        x_yunshu.reserve_quota(300)
        x_yunshu.reserve_quota(300)  # the same HTTP request: no second hold
        assert info.quota_reserved == 300
        other = _request_info(rec.id)
        t2 = current_request_info.set(other)
        try:
            x_yunshu.reserve_quota(10**6)  # takes the remaining 200
            assert other.quota_reserved == 200
            third = _request_info(rec.id)
            t3 = current_request_info.set(third)
            try:
                with pytest.raises(HTTPException) as ei:
                    x_yunshu.reserve_quota(5)
                assert (
                    ei.value.status_code == 429
                    and int(ei.value.headers["Retry-After"]) >= 1
                )
            finally:
                current_request_info.reset(t3)
        finally:
            current_request_info.reset(t2)
    finally:
        current_request_info.reset(tok)


def test_account_tokens_counts_routes_without_record_done(store):
    rec, _ = store.create("t", quotas={"tokens_per_day": 100})
    tok = x_yunshu._scope_state.set({"api_key_id": rec.id})
    try:
        x_yunshu.account_tokens(prompt=60)  # an embeddings request
        # audio / Tavily text
        x_yunshu.account_tokens(completion=x_yunshu.approx_tokens("x" * 160))
    finally:
        x_yunshu._scope_state.reset(tok)
    assert (
        store.ledger.window(rec.id, __import__("time").time())["window"]["tokens"]
        == 100
    )
    with pytest.raises(QuotaExceededError):
        store.admit(
            __import__(
                "yunshu_gateway.security.principal", fromlist=["Principal"]
            ).Principal("key", frozenset({"infer"}), rec.id)
        )
