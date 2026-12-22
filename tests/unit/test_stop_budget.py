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
    assert "ExitTimeOut" in stop_budget.stale_exit_timeout(path)
    path.write_bytes(plistlib.dumps(service.build_plist(["yunshu", "serve"])))
    assert stop_budget.stale_exit_timeout(path) is None


def test_start_restart_and_doctor_name_every_outdated_agent(tmp_path, monkeypatch):
    import plistlib

    from yunshu_engine import paths
    from yunshu_gateway.diagnostics import runtime

    engine, console = tmp_path / "e.plist", tmp_path / "c.plist"
    for p in (engine, console):
        p.write_bytes(plistlib.dumps({"Label": "x", "ExitTimeOut": 5}))
    monkeypatch.setattr(service, "_plist", lambda: engine)
    monkeypatch.setattr(service, "_console_plist", lambda: console)
    assert [w.split()[0] for w in service.outdated_agents()] == ["e.plist", "c.plist"]
    monkeypatch.setattr(paths, "launch_agent_plist", lambda: engine)
    monkeypatch.setattr(paths, "console_launch_agent_plist", lambda: console)
    check = runtime.check_service()
    assert (
        check.status == "warn"
        and "e.plist" in check.detail
        and "c.plist" in check.detail
    )

    said = []
    monkeypatch.setattr(
        service.console, "print", lambda text, *a, **k: said.append(text)
    )
    monkeypatch.setattr(service, "_loaded", lambda: True)
    monkeypatch.setattr(service, "_console_loaded", lambda: True)
    ok = type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()
    monkeypatch.setattr(service, "_launchctl", lambda *a: ok)
    service.start()
    service.restart()
    assert sum("e.plist" in t for t in said) == 2


def test_the_clock_is_cleared_when_the_app_has_stopped():
    from fastapi.testclient import TestClient

    from yunshu_gateway.main import create_app

    with TestClient(create_app()):
        stop_budget.begin()
    assert not stop_budget.replies_must_end()
    assert stop_budget.limit(60.0) == 60.0 and stop_budget._began is None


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
