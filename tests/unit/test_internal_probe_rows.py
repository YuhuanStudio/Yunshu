"""Our own probes are listed like any request but stay out of latency and hit rate figures."""

from __future__ import annotations

import time

from yunshu_gateway import history, x_yunshu
from yunshu_gateway.net.loopback import is_internal_probe


def _scope(peer: str, *headers: tuple[bytes, bytes]) -> dict:
    return {"headers": list(headers), "client": (peer, 1)}


MARK = (b"x-yunshu-internal", b"1")


def test_only_a_direct_loopback_peer_can_mark_itself():
    assert is_internal_probe(_scope("127.0.0.1", MARK))
    assert is_internal_probe(_scope("::1", MARK))
    assert not is_internal_probe(_scope("192.0.2.7", MARK))
    assert not is_internal_probe(_scope("127.0.0.1", MARK, (b"x-forwarded-for", b"a")))
    assert not is_internal_probe(_scope("127.0.0.1"))


def _row(ttft, **extra):
    return {
        "t": time.time(),
        "ttft_ms": ttft,
        "prompt_tokens": 10,
        "completion_tokens": 1,
        **extra,
    }


def test_probes_and_background_stay_out_of_ttft_and_last(monkeypatch):
    registry = x_yunshu._Registry()
    monkeypatch.setattr(x_yunshu, "registry", registry)
    registry.record_done(_row(70.0, request_id="real", **{"class": "interactive"}))
    registry.record_done(_row(9000.0, request_id="bg", **{"class": "background"}))
    registry.record_done(_row(5000.0, request_id="probe", internal=True))
    row = history.sample_row()
    assert row["ttft_p50_ms"] == 70.0
    assert row["ttft_p95_ms"] == 70.0
    assert registry.last()["request_id"] == "bg"
    assert len(registry.recent_entries()) == 3


def test_the_console_log_keeps_what_the_latency_figures_leave_out(tmp_path):
    from yunshu_console.store import HistoryStore

    store = HistoryStore(tmp_path / "h.db", ("ttft_p50_ms",))
    store.add_request(
        _row(1.0, request_id="p", internal=True, **{"class": "background"})
    )
    (kept,) = store.requests_page()["data"]
    assert kept["class"] == "background" and kept["internal"] == 1
