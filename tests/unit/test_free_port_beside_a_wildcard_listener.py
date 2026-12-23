"""12-24: a measuring script picked port 18999, on which the resident console listens (on every address). The bind to
127.0.0.1 worked, the request reached the console, which passed it on to the live server."""

import re
import socket
from pathlib import Path

import pytest

from yunshu_verify import serverlaunch

REPO = Path(__file__).resolve().parents[2]


def test_a_port_with_a_wildcard_listener_is_not_free(monkeypatch):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", 0))
        s.listen()
        taken = s.getsockname()[1]
        monkeypatch.setattr(serverlaunch, "PORTS", range(taken, taken + 1))
        assert serverlaunch.answers(taken)
        with pytest.raises(RuntimeError, match="no free port"):
            serverlaunch.free_port()


def test_no_script_picks_the_resident_consoles_port():
    reach = re.compile(r"range\(18990, 19000\)|range\(18999, |last=18999|\"18999\"\)")
    found = [
        str(f.relative_to(REPO))
        for f in sorted((REPO / "scripts").rglob("*.py"))
        if reach.search(f.read_text())
    ]
    assert found == []
