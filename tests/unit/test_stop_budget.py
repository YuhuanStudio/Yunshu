"""A server stop has one bound: the service definition gives launchd at least that long."""

from __future__ import annotations

import signal

from yunshu_cli import service
from yunshu_engine import stop_budget


def test_service_definition_outlasts_the_stop(monkeypatch):
    monkeypatch.delenv("YUNSHU_DRAIN_TIMEOUT", raising=False)
    plist = service.build_plist(["yunshu", "serve"])
    # drain, engine wait, cache spill, writer drain
    assert plist["ExitTimeOut"] >= 30 + 10 + 20 + 60 + stop_budget.EXIT_MARGIN_SECONDS
    monkeypatch.setenv("YUNSHU_DRAIN_TIMEOUT", "300")
    assert service.build_plist(["yunshu", "serve"])["ExitTimeOut"] >= 420


def test_old_definition_is_reported(tmp_path):
    import plistlib

    path = tmp_path / "a.plist"
    path.write_bytes(plistlib.dumps({"Label": "x"}))
    assert "ExitTimeOut" in service.stale_exit_timeout(path)
    path.write_bytes(plistlib.dumps(service.build_plist(["yunshu", "serve"])))
    assert service.stale_exit_timeout(path) is None


def test_every_step_shares_one_deadline(monkeypatch):
    monkeypatch.setenv("YUNSHU_DRAIN_TIMEOUT", "30")
    now = [1000.0]
    monkeypatch.setattr(stop_budget.time, "monotonic", lambda: now[0])
    stop_budget.reset()
    assert stop_budget.limit(60.0) == 60.0 and not stop_budget.replies_must_end()
    stop_budget.begin()
    assert stop_budget.drain_left() == 30.0 and not stop_budget.replies_must_end()
    now[0] += 28.5
    assert stop_budget.replies_must_end()
    now[0] += 1000
    assert stop_budget.limit(60.0) == 0.0 and stop_budget.drain_left() == 0.0
    stop_budget.reset()


def test_the_signal_starts_the_clock(monkeypatch):
    from yunshu_gateway import event_hub

    monkeypatch.setenv("YUNSHU_DRAIN_TIMEOUT", "30")

    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    seen = []
    try:
        signal.signal(signal.SIGTERM, lambda *a: seen.append(a[0]))
        stop_budget.begin()
        event_hub.close_streams_on_signals((signal.SIGTERM,))
        assert stop_budget.drain_left() == 30.0  # a new startup resets it
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert seen and stop_budget.drain_left() < 30.0
    finally:
        for s, h in before.items():
            signal.signal(s, h)
        event_hub._CLOSING.clear()
        stop_budget.reset()
