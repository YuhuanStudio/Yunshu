"""Usage counters survive a failed write, an idle server and a damaged usage file; no write per request."""

import json
import time

import pytest

from yunshu_gateway.security import quota

Q = {"requests_per_day": 5}


@pytest.fixture
def path(tmp_path):
    return tmp_path / "keys-usage.json"


def _ledger(path):
    return quota.QuotaLedger(path, lambda: {"k"})


def _requests(path):
    return _ledger(path).window("k", time.time())["window"]["requests"]


def test_a_failed_write_is_retried(path, monkeypatch):
    ledger = _ledger(path)
    ledger.admit("k", Q, time.time())
    real = ledger._write

    def full(*a):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ledger, "_write", full)
    ledger.flush()
    monkeypatch.setattr(ledger, "_write", real)
    ledger.flush()  # no new usage in between
    assert _requests(path) == 1


def test_an_idle_server_still_writes_the_last_usage(path, monkeypatch):
    monkeypatch.setattr(quota, "FLUSH_S", 0.2)
    ledger = _ledger(path)
    for _ in range(3):
        ledger.admit("k", Q, time.time())
    assert not path.exists()  # not a write per request
    deadline = time.monotonic() + 5
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert _requests(path) == 3


@pytest.mark.parametrize("bad", ["{ not json", "[]", '{"keys": {"k": 3}}'])
def test_a_damaged_usage_file_is_kept_aside_with_the_history(path, bad):
    archive = path.with_name("keys-usage-days.jsonl")
    line = json.dumps({"key": "k", "day": "2026-01-01", "move": 4, "requests": 9})
    archive.write_text(line + "\n")
    path.write_text(bad)
    ledger = _ledger(path)
    assert archive.read_text() == line + "\n"
    assert [p.read_text() for p in path.parent.glob("*.unreadable-*")] == [bad]
    ledger.admit("k", Q, time.time())
    ledger.flush()
    assert ledger.usage({"k": "n"})[0]["requests"] == 9


def test_a_missing_usage_file_keeps_the_archived_history(path):
    archive = path.with_name("keys-usage-days.jsonl")
    line = json.dumps({"key": "k", "day": "2026-01-01", "move": 4, "requests": 9})
    archive.write_text(line + "\n")
    ledger = _ledger(path)
    assert archive.read_text() == line + "\n"
    ledger.admit("k", Q, time.time())
    assert ledger.usage({"k": "n"})[0]["requests"] == 9


def test_the_writer_gets_copies(path, monkeypatch):
    ledger = _ledger(path)
    ledger.admit("k", Q, time.time())
    written = []
    monkeypatch.setattr(ledger, "_write", lambda p, payload: written.append(payload))
    ledger.flush()
    state = ledger._state["k"]
    row = written[0]["keys"]["k"]
    assert row["buckets"][0] is not state.buckets[0]
    assert all(row["days"][d] is not state.days[d] for d in row["days"])


DAY = 86400.0


@pytest.mark.parametrize("ahead", [400 * DAY, 2 * DAY])
def test_a_clock_that_was_ahead_does_not_lock_the_key(path, ahead, monkeypatch):
    monkeypatch.setattr(quota, "_BEHIND_CONFIRM_S", 0.0)
    ledger = _ledger(path)
    now = 1_800_000_000.0
    ledger.admit("k", Q, now + ahead)  # one request while the clock was wrong
    ledger.release("k")
    for day in range(12):
        ledger.admit("k", Q, now + day * 1.01 * DAY)
        ledger.release("k")


def test_a_saved_future_bucket_is_counted_now_and_ages_out(path, monkeypatch):
    monkeypatch.setattr(quota, "_BEHIND_CONFIRM_S", 0.0)
    ledger = _ledger(path)
    now = time.time()
    for _ in range(Q["requests_per_day"]):
        ledger.admit("k", Q, now + 400 * DAY)
        ledger.release("k")
    ledger.flush()
    ledger = _ledger(path)  # the clock is right again
    with pytest.raises(quota.QuotaExceededError):
        ledger.admit("k", Q, time.time())  # what was counted still counts
    ledger.admit("k", Q, time.time() + 1.1 * DAY)  # for one day, not for ever


def test_a_clock_turned_back_and_forth_resets_nothing(path, monkeypatch):
    ledger = _ledger(path)
    now = time.time()
    for _ in range(Q["requests_per_day"]):
        ledger.admit("k", Q, now)
        ledger.release("k")
    with pytest.raises(quota.QuotaExceededError):
        ledger.admit("k", Q, now - 2 * DAY)  # turned back
    with pytest.raises(quota.QuotaExceededError):
        ledger.admit("k", Q, now + 60)  # and right again
    clock = [1000.0]
    monkeypatch.setattr(quota.time, "monotonic", lambda: clock[0])
    with pytest.raises(quota.QuotaExceededError):
        ledger.admit("k", Q, now - 2 * DAY)
    clock[0] += quota._BEHIND_CONFIRM_S + 1  # it stayed back: count the usage from here
    with pytest.raises(quota.QuotaExceededError):
        ledger.admit("k", Q, now - 2 * DAY + 360)
    ledger.admit("k", Q, now - DAY + 3600)
