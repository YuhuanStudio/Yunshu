"""Shared helpers of test_network_policy.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import socket


def fake_dns(monkeypatch, *answers):
    """socket.getaddrinfo returns the next answer per call (the last repeats)."""
    calls: list[str] = []

    def gai(host, port, *a, **k):
        calls.append(host)
        ip = answers[min(len(calls) - 1, len(answers) - 1)]
        fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(fam, socket.SOCK_STREAM, 0, "", (ip, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", gai)
    return calls
