"""Failed benchmark startup must release its own server and parent log handle."""

from __future__ import annotations

import importlib.util
import socket

import pytest

from tests.support.harness_path import harness_path


def _reserved_ports(k: int) -> list[int]:
    """k distinct kernel-assigned free ports: bind 0, read back, release.

    The tests never hold a fixed port — the fixed 28990-28995 pool collided with whatever
    else held 28990 on the shared M3 helper (test_free_ports_raises_after_the_bounded_wait,
    12-17 gate run 1: OSError [Errno 48] on the test's own hold bind, while the test passed
    in the other four runs), and a fixed port is a "probably free" port by definition.
    free_ports iterates PORT_RANGE and only indexes [0]/[-1] for its message, so a list of
    reserved ports stands in for the range."""
    out = []
    while len(out) < k:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            p = s.getsockname()[1]
        if p not in out:
            out.append(p)
    return out


@pytest.fixture
def servers(monkeypatch, tmp_path):
    path = harness_path("agentic/servers.py")
    spec = importlib.util.spec_from_file_location("agentic_servers_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "SERVER_HOME", tmp_path / "home")
    return module


@pytest.mark.parametrize("failure", ["timeout", "interrupt", "launch"])
def test_failed_start_cleans_up_owned_process(servers, monkeypatch, tmp_path, failure):
    logs = []

    class Process:
        returncode = None
        pid = 123456

        def poll(self):
            return None

    def launch(*args, **kwargs):
        logs.append(kwargs["stdout"])
        if failure == "launch":
            raise OSError("cannot launch")
        return Process()

    server = servers.Server("yunshu", "existing-model", 18999, tmp_path / "server.log")
    cleaned = []
    monkeypatch.setattr(servers.subprocess, "Popen", launch)
    monkeypatch.setattr(server, "kill", lambda: cleaned.append(server.proc))
    if failure == "interrupt":

        def interrupted():
            raise KeyboardInterrupt()

        monkeypatch.setattr(servers.time, "monotonic", interrupted)
        error = KeyboardInterrupt
    else:
        error = OSError if failure == "launch" else RuntimeError
    with pytest.raises(error):
        server.start(ready_timeout=0)
    assert len(cleaned) == 1
    assert logs[0].closed
    assert (cleaned[0] is None) is (failure == "launch")


def _hold(servers, ports):
    socks = []
    for p in ports:
        s = socket.socket()
        s.bind(("127.0.0.1", p))
        s.listen()
        socks.append(s)
    return socks


def test_free_ports_waits_for_a_port_then_succeeds(servers, monkeypatch):
    reserved = _reserved_ports(2)
    monkeypatch.setattr(servers, "PORT_RANGE", reserved)
    socks = _hold(servers, reserved)
    ticks = []

    def sleep(_):
        ticks.append(1)
        if len(ticks) == 2:
            for s in socks:
                s.close()

    try:
        assert (
            servers.free_ports(2, wait_s=60, interval_s=0.01, sleep=sleep) == reserved
        )
    finally:
        for s in socks:
            s.close()
    assert len(ticks) == 2


def test_free_ports_raises_after_the_bounded_wait(servers, monkeypatch):
    reserved = _reserved_ports(1)
    monkeypatch.setattr(servers, "PORT_RANGE", reserved)
    socks = _hold(servers, reserved)
    now = [0.0]
    try:
        with pytest.raises(RuntimeError, match="no free port"):
            servers.free_ports(
                1,
                wait_s=10,
                interval_s=3,
                sleep=lambda d: now.__setitem__(0, now[0] + d),
                clock=lambda: now[0],
            )
    finally:
        for s in socks:
            s.close()
    assert now[0] == 10


def test_start_server_retries_on_a_bind_race(servers, monkeypatch, tmp_path):
    reserved = _reserved_ports(6)
    monkeypatch.setattr(servers, "PORT_RANGE", reserved)
    made = []

    class Fake:
        def __init__(self, port):
            self.port = port
            self.log = tmp_path / f"{port}.log"
            made.append(port)

        def start(self):
            if len(made) < 3:
                self.log.write_text("OSError: address already in use\n")
                raise RuntimeError("server exited early rc=1")
            return self

        def log_tail(self):
            return self.log.read_text()

    server, picked = servers.start_server(2, Fake, wait_s=0)
    assert made == reserved[:3]
    assert server.port == reserved[2] and len(picked) == 2


def test_start_server_does_not_retry_other_failures(servers, monkeypatch, tmp_path):
    reserved = _reserved_ports(2)
    monkeypatch.setattr(servers, "PORT_RANGE", reserved)
    made = []

    class Fake:
        def __init__(self, port):
            made.append(port)
            self.log = tmp_path / "x.log"
            self.log.write_text("model load failed\n")

        def start(self):
            raise RuntimeError("server exited early")

        def log_tail(self):
            return self.log.read_text()

    with pytest.raises(RuntimeError):
        servers.start_server(1, Fake, wait_s=0)
    assert len(made) == 1


def test_server_home_can_be_isolated_by_job(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTIC_SERVER_HOME", str(tmp_path / "owned-home"))
    path = harness_path("agentic/servers.py")
    spec = importlib.util.spec_from_file_location("isolated_agentic_servers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert tmp_path / "owned-home" == module.SERVER_HOME


def test_server_env_caps_apc_disk_tier(servers, monkeypatch, tmp_path):
    seen = {}

    def launch(*args, **kwargs):
        seen.update(kwargs["env"])
        raise OSError("stop here")

    monkeypatch.delenv("YUNSHU_APC_DISK_GB", raising=False)
    monkeypatch.setattr(servers.subprocess, "Popen", launch)
    server = servers.Server("yunshu", "existing-model", 18999, tmp_path / "s.log")
    with pytest.raises((OSError, RuntimeError)):
        server.start(ready_timeout=1)
    assert seen["YUNSHU_APC_DISK_GB"] == "16"
