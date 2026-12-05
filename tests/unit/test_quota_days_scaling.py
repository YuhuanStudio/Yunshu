"""The usage file a flush rewrites does not grow with the years of per-day history."""

import json
import time

import pytest

from yunshu_gateway.security import quota
from yunshu_gateway.security.quota import QuotaLedger, _day


@pytest.mark.parametrize("n_days", [10, 40, 160])
def test_flush_rewrites_a_bounded_file(tmp_path, n_days):
    led = QuotaLedger(tmp_path / "keys-usage.json", lambda: {"k"})
    led.ensure(["k"])
    now = time.time()
    st = led._state["k"]
    for i in range(n_days):
        st.days[_day(now - i * 86400)] = {"requests": i + 1, "prompt_tokens": 7}
    led._dirty = True
    led.flush()
    main = json.loads((tmp_path / "keys-usage.json").read_text())
    assert len(main["keys"]["k"]["days"]) <= quota.HOT_DAYS + 1  # old: n_days
    # nothing is lost: the usage view merges the archive, and a reload sees the same rows
    rows = led.usage({"k": "key"})
    assert len(rows) == n_days
    assert sum(r["requests"] for r in rows) == n_days * (n_days + 1) // 2
    led2 = QuotaLedger(tmp_path / "keys-usage.json", lambda: {"k"})
    assert len(led2.usage({"k": "key"})) == n_days
    # a second flush does not re-append the archived days
    led._dirty = True
    led.flush()
    assert len(
        (tmp_path / "keys-usage-days.jsonl").read_text().splitlines()
    ) == n_days - len(main["keys"]["k"]["days"])


def _archive_one_old_day(tmp_path):
    led = QuotaLedger(tmp_path / "keys-usage.json", lambda: {"k"})
    led.ensure(["k"])
    old = _day(time.time() - 100 * 86400)
    led._state["k"].days[old] = {"requests": 5, "prompt_tokens": 7}
    led._dirty = True
    led.flush()
    assert old not in led._state["k"].days  # archived
    return led, old


def test_a_late_increment_to_an_archived_day_adds_to_it(tmp_path):
    led, old = _archive_one_old_day(tmp_path)
    led._state["k"].days[old] = {"requests": 2, "prompt_tokens": 1}
    assert [r["requests"] for r in led.usage({"k": "key"}) if r["day"] == old] == [7]
    led._dirty = True
    led.flush()  # archives the day a second time
    rows = [r for r in led.usage({"k": "key"}) if r["day"] == old]
    assert [(r["requests"], r["prompt_tokens"]) for r in rows] == [(7, 8)]
    led2 = QuotaLedger(tmp_path / "keys-usage.json", lambda: {"k"})
    assert [r["requests"] for r in led2.usage({"k": "key"}) if r["day"] == old] == [7]


def test_usage_parses_the_archive_outside_the_accounting_lock(tmp_path, monkeypatch):
    led, old = _archive_one_old_day(tmp_path)
    held = []
    real = led._archived

    def spy():
        held.append(led._lock.locked())
        return real()

    monkeypatch.setattr(led, "_archived", spy)
    assert led.usage({"k": "key"})
    assert held == [False]


def test_archive_parse_is_cached_until_the_file_changes(tmp_path):
    led, old = _archive_one_old_day(tmp_path)
    first = led._archived()
    assert led._archived() is first
    with led.archive_path.open("a", encoding="ascii") as f:
        f.write(json.dumps({"key": "k", "day": "2000-01-01", "requests": 1}) + "\n")
    assert led._archived() is not first and ("k", "2000-01-01") in led._archived()


def test_a_crash_between_the_archive_append_and_the_main_write_does_not_double_count(
    tmp_path, monkeypatch
):
    led = QuotaLedger(tmp_path / "keys-usage.json", lambda: {"k"})
    led.ensure(["k"])
    old = _day(time.time() - 100 * 86400)
    led._state["k"].days[old] = {"requests": 5}
    led._dirty = True

    def crash(self, path, payload):
        raise OSError("crash before the main file is rewritten")

    monkeypatch.setattr(QuotaLedger, "_write", crash)
    led.flush()  # the archive line is appended, the main write fails
    monkeypatch.undo()
    assert [r["requests"] for r in led.usage({"k": "key"}) if r["day"] == old] == [5]
    # the same crash seen by a restarted process: main still has the day, the archive has an uncommitted move
    (tmp_path / "keys-usage.json").write_text(
        json.dumps(
            {
                "version": 1,
                "last_move_id": 0,
                "keys": {"k": {"days": {old: {"requests": 5}}, "buckets": []}},
            }
        )
    )
    (tmp_path / "keys-usage-days.jsonl").write_text(
        json.dumps({"key": "k", "day": old, "move": 1, "requests": 5}) + "\n"
    )
    led2 = QuotaLedger(tmp_path / "keys-usage.json", lambda: {"k"})
    assert [r["requests"] for r in led2.usage({"k": "key"}) if r["day"] == old] == [5]
    led2._dirty = True
    led2.flush()  # the move is redone under the same id; the void line is gone
    assert [r["requests"] for r in led2.usage({"k": "key"}) if r["day"] == old] == [5]
    assert len((tmp_path / "keys-usage-days.jsonl").read_text().splitlines()) == 1
    led3 = QuotaLedger(tmp_path / "keys-usage.json", lambda: {"k"})
    assert [r["requests"] for r in led3.usage({"k": "key"}) if r["day"] == old] == [5]
