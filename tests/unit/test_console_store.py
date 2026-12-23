"""The console process's history store: rollups, retention, restart persistence, the size cap, gaps,
events, and request metadata only."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest

from yunshu_console.store import HistoryStore, request_row

FIELDS = ("decode_tps", "peak_gb", "rss_gb")
T0 = 1_800_000_000  # a round second well in the past of any clock the tests set


class Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def mk(tmp_path: Path, clock: Clock | None = None, **kw) -> HistoryStore:
    return HistoryStore(
        tmp_path / "h.sqlite",
        FIELDS,
        clock=clock or Clock(T0 + 7200),
        flush_s=3600,
        **kw,
    )


def feed(
    store: HistoryStore, start: int, seconds: int, tps=lambda i: float(i % 10)
) -> None:
    for i in range(seconds):
        store.add_sample(
            start + i, {"decode_tps": tps(i), "peak_gb": 10 + i, "rss_gb": 5.0}
        )
    store.flush()


def test_rollups_average_and_peaks_take_the_max(tmp_path):
    s = mk(tmp_path)
    feed(s, T0, 120)  # two full minutes
    m10 = s._db.execute("SELECT t, decode_tps, peak_gb FROM m10 ORDER BY t").fetchall()
    assert len(m10) == 12
    assert m10[0] == (T0, 4.5, 19)  # mean of 0..9, max of 10..19
    m60 = s._db.execute("SELECT t, decode_tps, peak_gb FROM m60 ORDER BY t").fetchall()
    assert len(m60) == 2 and m60[0][0] == T0 // 60 * 60
    s.close()


def test_null_fields_stay_null_and_are_not_zero(tmp_path):
    s = mk(tmp_path)
    for i in range(20):
        s.add_sample(T0 + i, {"decode_tps": None, "peak_gb": 1.0, "rss_gb": None})
    s.flush()
    out = s.read(since=T0 - 1, until=T0 + 100)
    assert all(v is None for v in out["series"]["decode_tps"])
    assert out["series"]["peak_gb"][0] == 1.0
    s.close()


def test_read_picks_the_tier_that_covers_the_range(tmp_path):
    clock = Clock(T0 + 30 * 3600)
    s = mk(tmp_path, clock)
    feed(s, T0 + 3600 * 5, 600)  # 25 hours old: only the 1-minute tier still has it
    clock.t = T0 + 3600 * 5 + 600 + 25 * 3600
    assert s.tier_for(clock.t - 600, None) == "m1"
    assert s.tier_for(clock.t - 7200, None) == "m10"
    assert s.tier_for(clock.t - 2 * 86400, None) == "m60"
    assert s.tier_for(clock.t - 600, step=60) == "m60"
    out = s.read(since=T0 + 3600 * 5 - 1, until=T0 + 3600 * 5 + 700, step=60)
    assert out["tier"] == "m60" and out["resolution_s"] == 60
    s.close()


def test_retention_prunes_each_tier_by_its_own_window(tmp_path):
    clock = Clock(T0 + 600)
    s = mk(tmp_path, clock, retention_days=1)
    feed(s, T0, 600)
    clock.t = T0 + 600 + 2 * 3600  # two hours later: m1 (1 h) is gone, m10 (24 h) stays
    s.add_sample(clock.t, {"decode_tps": 1.0, "peak_gb": 1, "rss_gb": 1})
    s.flush()
    count = lambda tb: s._db.execute(f"SELECT COUNT(*) FROM {tb}").fetchone()[0]  # noqa: E731
    assert count("m1") == 1
    assert count("m10") >= 60
    clock.t = T0 + 600 + 2 * 86400  # past the retention: even m60 is empty
    s.add_sample(clock.t, {"decode_tps": 1.0, "peak_gb": 1, "rss_gb": 1})
    s.flush()
    assert count("m10") == 1 and count("m60") == 1
    s.close()


def test_survives_a_restart_and_keeps_the_gap_as_a_gap(tmp_path):
    clock = Clock(T0 + 400)
    s = mk(tmp_path, clock)
    feed(s, T0, 60)
    s.close()
    s2 = mk(tmp_path, clock)  # the process came back after the engine was down
    feed(s2, T0 + 300, 60)
    out = s2.read(since=T0 - 1, until=T0 + 400)
    assert len(out["series"]["t"]) == 120
    assert out["gaps"] == [[T0 + 60, T0 + 300]]
    s2.close()


def test_the_size_cap_trims_the_oldest_rows(tmp_path):
    clock = Clock(T0 + 10)
    s = mk(tmp_path, clock, max_bytes=120_000, retention_days=365)
    rows = [
        {
            "request_id": f"req_{i}",
            "t": T0 + i,
            "model": "m",
            "status": 200,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "key_name": "x" * 60,
        }
        for i in range(4000)
    ]
    for r in rows:
        s.add_request(r)
    s.flush()
    assert s.size_bytes() <= 120_000
    page = s.requests_page(limit=5)
    assert page["data"][0]["request_id"] == "req_3999", "the newest survive"
    assert s._db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] < 4000
    s.close()


def test_requests_hold_metadata_only(tmp_path):
    row = request_row(
        {
            "request_id": "req_1",
            "t": T0,
            "model": "org/m",
            "path": "/v1/chat/completions",
            "status": 200,
            "stream": True,
            "prompt_tokens": 12,
            "completion_tokens": 7,
            "cached_tokens": 4,
            "ttft_ms": 120.5,
            "decode_tps": 40.0,
            "finish_reason": "stop",
            "key_name": "laptop",
            # none of these may reach the file:
            "messages": [{"role": "user", "content": "SECRET PROMPT"}],
            "output": "SECRET OUTPUT",
            "authorization": "Bearer SECRET",
            "client": "10.0.0.7",
        }
    )
    assert row is not None
    assert set(row) == set(
        [
            "request_id",
            "t",
            "t_start",
            "model",
            "path",
            "stream",
            "status",
            "finish_reason",
            "prompt_tokens",
            "completion_tokens",
            "cached_tokens",
            "prefill_tps",
            "decode_tps",
            "ttft_ms",
            "queue_wait_ms",
            "total_ms",
            "key_name",
            "engine_url",
            "engine_started",
            "cancelled",
            "modality",
            "duration_s",
            "items",
            "chars",
            "audio_s",
            "steps",
            "images",
            "docs",
            "pages",
            "class",
            "internal",
        ]
    )
    s = mk(tmp_path)
    s.add_request(row)
    s.close()
    raw = (tmp_path / "h.sqlite").read_bytes()
    for wal in (tmp_path / "h.sqlite-wal",):
        if wal.exists():
            raw += wal.read_bytes()
    assert b"SECRET" not in raw and b"10.0.0.7" not in raw
    cols = {
        r[1]
        for r in sqlite3.connect(tmp_path / "h.sqlite").execute(
            "PRAGMA table_info(requests)"
        )
    }
    assert not {"messages", "output", "prompt", "content", "authorization"} & cols


def test_request_rows_reject_unusable_ids_and_odd_values():
    assert request_row({"request_id": "bad id\n", "t": 1}) is None
    assert request_row({"request_id": "ok", "t": float("nan")}) is None
    r = request_row(
        {"request_id": "ok", "t": 1, "model": "a b\x00", "ttft_ms": float("inf")}
    )
    assert r and r["model"] is None and r["ttft_ms"] is None


def test_requests_are_paged_newest_first_with_a_cursor(tmp_path):
    s = mk(tmp_path)
    for i in range(7):
        s.add_request(
            {"request_id": f"r{i}", "t": T0 + i, "model": "m" if i % 2 else "n"}
        )
    first = s.requests_page(limit=3)
    assert [r["request_id"] for r in first["data"]] == ["r6", "r5", "r4"]
    second = s.requests_page(limit=3, before=first["next_cursor"])
    assert [r["request_id"] for r in second["data"]] == ["r3", "r2", "r1"]
    last = s.requests_page(limit=3, before=second["next_cursor"])
    assert [r["request_id"] for r in last["data"]] == ["r0"] and last[
        "next_cursor"
    ] is None
    assert [r["request_id"] for r in s.requests_page(limit=9, model="m")["data"]] == [
        "r5",
        "r3",
        "r1",
    ]
    with pytest.raises(ValueError):
        s.requests_page(before="nonsense")
    s.close()


def test_a_step_larger_than_the_tier_rebuckets(tmp_path):
    s = mk(tmp_path)
    feed(s, T0, 100)
    out = s.read(since=T0 - 1, until=T0 + 100, step=30)
    assert out["resolution_s"] == 30
    assert len(out["series"]["t"]) in (3, 4)
    s.close()


def test_the_writer_thread_flushes_in_the_background(tmp_path):
    s = HistoryStore(tmp_path / "w.sqlite", FIELDS, flush_s=0.05, clock=Clock(T0 + 100))
    s.start()
    s.add_sample(T0 + 1, {"decode_tps": 1.0, "peak_gb": 1, "rss_gb": 1})
    for _ in range(100):
        if s._db.execute("SELECT COUNT(*) FROM m1").fetchone()[0]:
            break
        threading.Event().wait(0.05)
    assert s._db.execute("SELECT COUNT(*) FROM m1").fetchone()[0] == 1
    s.close()


def test_events_are_kept_with_their_detail_and_read_back_in_range(tmp_path):
    clock = Clock(T0 + 1000)
    s = mk(tmp_path, clock)
    s.add_event(T0 + 10, "engine_unreachable", {"reason": "ConnectError"})
    s.add_event(T0 + 99, "engine_reachable", {"down_s": 89.0})
    s.add_event(T0 + 500, "model_loaded", {"model": "m"})
    s.flush()
    out = s.read(since=T0, until=T0 + 200)
    kinds = [(e["kind"], e["detail"]) for e in out["events"]]
    assert kinds == [
        ("engine_unreachable", {"reason": "ConnectError"}),
        ("engine_reachable", {"down_s": 89.0}),
    ]
    s.close()
    again = mk(tmp_path, clock)
    assert [e["kind"] for e in again.events_between(T0, T0 + 1000)][
        -1
    ] == "model_loaded"
    again.close()


def test_old_events_are_pruned_with_the_retention(tmp_path):
    clock = Clock(T0 + 10)
    s = mk(tmp_path, clock, retention_days=1)
    s.add_event(T0 + 1, "x")
    s.flush()
    clock.t = T0 + 3 * 86400
    s.add_event(clock.t, "y")
    s.flush()
    assert [e["kind"] for e in s.events_between(0, clock.t + 1)] == ["y"]
    s.close()


def test_finished_request_rows_keep_their_total_duration(tmp_path):
    s = mk(tmp_path)
    s.add_request(
        {
            "request_id": "req_a",
            "t": T0 + 5,
            "t0_wall": T0 + 1,
            "offsets_ms": {"admit": 1.0, "first_token": 300.0, "done": 4000.0},
        }
    )
    s.add_request({"request_id": "req_b", "t": T0 + 6, "total_ms": 12.5})
    rows = {r["request_id"]: r for r in s.requests_page(10)["data"]}
    assert rows["req_a"]["total_ms"] == 4000.0 and rows["req_a"]["t_start"] == T0 + 1
    assert rows["req_b"]["total_ms"] == 12.5


def test_non_text_request_keeps_its_family_and_what_it_measured(tmp_path):
    s = mk(tmp_path)
    s.add_request(
        {
            "request_id": "emb1",
            "t": T0 + 100.0,
            "model": "emb-1",
            "path": "/v1/embeddings",
            "status": 200,
            "modality": "embedding",
            "items": 32,
            "prompt_tokens": 640,
            "duration_s": 0.4,
            "offsets_ms": {"done": 400.0},
        }
    )
    s.flush()
    row = s.requests_page(limit=5)["data"][0]
    assert row["modality"] == "embedding" and row["items"] == 32.0
    assert (
        row["duration_s"] == 0.4 and row["total_ms"] == 400.0 and row["audio_s"] is None
    )


def test_per_model_series_persist_roll_up_and_survive_a_restart(tmp_path):
    clock = Clock(T0 + 7200)
    store = mk(tmp_path, clock)
    # two minutes; the second model is loaded only for the second minute
    for i in range(120):
        per = {"llm": {"requests": 4.0, "active": float(i % 2), "mem_gb": 1.5}}
        if i >= 60:
            per["asr"] = {"requests": 2.0, "active": 0.0, "mem_gb": 0.5}
        store.add_model_sample(T0 + 7000 + i, per)
    store.flush()
    store.close()
    again = mk(tmp_path, clock)
    fine = again.read(T0 + 6990, T0 + 7200)["models"]  # the last hour: 1 s rows
    assert set(fine["series"]) == {"llm", "asr"} and len(fine["t"]) == 120
    assert fine["series"]["asr"]["mem_gb"][0] is None  # not loaded yet: unknown, not 0
    assert fine["series"]["asr"]["mem_gb"][-1] == 0.5
    # a coarser step averages
    coarse = again.read(T0 + 6990, T0 + 7200, step=60)["models"]
    assert len(coarse["t"]) <= 3
    assert all(v == 4.0 for v in coarse["series"]["llm"]["requests"] if v is not None)
    # 10 s rows beyond a day are pruned, 1 min rows stay
    clock.t = T0 + 7000 + 86400 * 2
    again.flush()
    again.add_model_sample(
        clock.t, {"llm": {"requests": 1.0, "active": 0.0, "mem_gb": 1.5}}
    )
    again.flush()
    old = again.read(T0 + 6990, T0 + 7200, step=60)["models"]
    assert len(old["t"]) >= 1 and old["series"]["llm"]["mem_gb"][0] == 1.5
    again.close()


def test_a_clock_far_ahead_at_start_expires_nothing_until_it_has_settled(
    tmp_path, monkeypatch
):
    from yunshu_console import store as st

    path = tmp_path / "w.sqlite"
    first = HistoryStore(path, FIELDS, clock=Clock(T0 + 7200))
    first.add_event(T0, "started")
    first.add_request({"request_id": "r1", "t": T0})
    first.flush()
    first.close()

    def rows(s):
        return s._db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]

    later = HistoryStore(path, FIELDS, clock=Clock(T0 + 400 * 86400))
    later.add_event(T0 + 400 * 86400, "again")
    later.flush()
    assert rows(later) == 1
    monkeypatch.setattr(
        st.time, "monotonic", lambda: later._opened + st.CLOCK_SETTLE_S + 1
    )
    later.add_event(T0 + 400 * 86400, "still")
    later.flush()
    assert rows(later) == 0  # it stayed late: retention applies
    later.close()
