"""A pinned engine outlives a console restart, and a console that is told to end says who was around."""

from __future__ import annotations

import signal

from yunshu_console import cli
from yunshu_console.discovery import Discovery


def test_the_pin_is_kept_and_unpinning_forgets_it(tmp_path):
    keep = tmp_path / "pin"
    url = "http://127.0.0.1:18990"
    first = Discovery([url], pin_file=keep)
    first.engines[url] = {"uptime_seconds": 1.0, "started_at": 0.0, "port": 18990}
    assert first.pin(url)
    again = Discovery([url], pin_file=keep)
    assert again.pinned == url
    again.engines[url] = dict(first.engines[url])
    other = "http://127.0.0.1:18991"
    again.engines[other] = {"uptime_seconds": 0.5, "started_at": 9.0, "port": 18991}
    again._select()
    assert again.selected == url
    assert again.pin(None) and Discovery([url], pin_file=keep).pinned is None


def test_the_note_names_young_programs_and_never_their_arguments():
    table = """
  10     1 01:02:03 /sbin/launchd
  20    10    00:05 /bin/zsh
  30    20    00:01 /usr/bin/python3
  40    10 2-00:00:00 /opt/x/python
"""
    young = cli.young_processes(table)
    assert young == [
        "20 zsh (parent 10 launchd, 00:05)",
        "30 python3 (parent 20 zsh, 00:01)",
    ]
    note = cli.shutdown_note(signal.SIGTERM)
    assert "SIGTERM" in note and "parent" in note
