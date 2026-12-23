"""m3_serve control loop: stop line, deadline and a dying server each end the wait with their own reason."""

import socket
import sys
import threading
import time

import pytest

from tests.support.harness_path import harness_path

sys.path.insert(0, str(harness_path("agent_compat")))
import m3_serve  # noqa: E402


def _listener():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    # The identity client opens four connections; a backlog of two can reset
    # the third connect on macOS before the server thread drains the queue.
    s.listen(8)
    return s, s.getsockname()[1]


def test_stop_line():
    s, port = _listener()

    def client():
        time.sleep(0.2)
        c = socket.create_connection(("127.0.0.1", port))
        c.sendall(b"stop\n")
        assert c.recv(32) == b"stopping\n"

    t = threading.Thread(target=client)
    t.start()
    assert m3_serve.wait_stop(s, time.monotonic() + 10, lambda: True) == "stop"
    t.join()


def test_garbage_does_not_stop_and_deadline_wins():
    s, port = _listener()
    threading.Thread(
        target=lambda: socket.create_connection(("127.0.0.1", port)).sendall(b"hello\n")
    ).start()
    assert m3_serve.wait_stop(s, time.monotonic() + 1.5, lambda: True) == "deadline"


def test_server_death_is_reported():
    s, _ = _listener()
    assert m3_serve.wait_stop(s, time.monotonic() + 10, lambda: False) == "server-died"


def test_port_outside_range_refused(tmp_path):
    assert (
        m3_serve.main(
            [
                "--model",
                "x",
                "--port",
                "8000",
                "--control-port",
                "18995",
                "--out",
                str(tmp_path / "o"),
            ]
        )
        == 2
    )


def test_control_identity_prevents_foreign_stop():
    s, port = _listener()
    replies = []

    def client():
        for message in (b"stop\n", b"ready other\n"):
            with socket.create_connection(("127.0.0.1", port)) as c:
                c.sendall(message)
        with socket.create_connection(("127.0.0.1", port)) as c:
            c.sendall(b"ready mine\n")
            replies.append(c.recv(256))
        with socket.create_connection(("127.0.0.1", port)) as c:
            c.sendall(b"stop mine\n")

    t = threading.Thread(target=client)
    t.start()
    assert (
        m3_serve.wait_stop(s, time.monotonic() + 10, lambda: True, identity="mine")
        == "stop"
    )
    t.join()
    assert replies == [b"ready mine\n"]


def _free_range_port() -> int:
    """A port m3_serve accepts that nothing listens on: it binds the control port for real."""
    for port in range(18990, 19000):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    pytest.skip("every port of 18990-18999 is in use")


def test_served_model_searches_only_the_local_stub(tmp_path, monkeypatch):
    seen = {}

    class Dead:
        pid = 0

        def poll(self):
            return 1

    def popen(cmd, env=None, **kw):
        # the served engine, not a helper process the stub may start
        if "yunshu_cli" in cmd:
            seen["env"] = env
        return Dead()

    monkeypatch.setattr(m3_serve.subprocess, "Popen", popen)
    monkeypatch.setattr(m3_serve.os, "killpg", lambda *a: None)
    rc = m3_serve.main(
        [
            "--model",
            "x",
            "--port",
            "18994",
            "--control-port",
            str(_free_range_port()),
            "--out",
            str(tmp_path / "o"),
        ]
    )
    assert rc == 1
    env = seen["env"]
    assert env["YUNSHU_WEB_SEARCH_PROVIDER"] == "searxng"
    assert env["YUNSHU_SEARXNG_URL"].startswith("http://127.0.0.1:")
    assert env["YUNSHU_WEB_FETCH_ALLOW_PRIVATE"] == "1"


def test_search_stub_answers_from_its_corpus():
    import json
    import urllib.request

    import fake_searxng

    srv, settings = fake_searxng.stub_env()
    try:
        with urllib.request.urlopen(
            settings["YUNSHU_SEARXNG_URL"] + "/search?q=yunshu&format=json"
        ) as r:
            hits = json.load(r)["results"]
        assert hits and all(h["url"].startswith("http://127.0.0.1:") for h in hits)
    finally:
        srv.shutdown()
