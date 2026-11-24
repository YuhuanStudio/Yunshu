"""The stream_client_case cell kind validates its spec and the shipped cell is well-formed."""

from __future__ import annotations

import pytest

from yunshu_verify import spec
from yunshu_verify.executors import lint
from yunshu_verify.executors.stream_client_case import validate


class _Cell:
    def __init__(self, params):
        self.params = params


def test_validate_rejects_malformed_requests():
    for bad in (
        {},
        {"requests": []},
        {"requests": [{"api": "chat.completions", "body": {}}]},  # no expect
        {"requests": [{"api": "x", "body": {}, "expect": [{}], "oops": 1}]},
        {"requests": [{"body": {}, "expect": [{}]}]},
    ):
        with pytest.raises(ValueError):
            validate(_Cell(bad))
    validate(
        _Cell(
            {
                "requests": [
                    {
                        "api": "chat.completions",
                        "body": {"model": "m"},
                        "expect": [{"json": "done", "type": "dict"}],
                    }
                ]
            }
        )
    )


def test_the_shipped_cell_lints_clean():
    cells = {c.id: c for c in spec.load_cells()}
    cell = cells["stream_client_chat"]
    assert cell.kind == "stream_client_case"
    assert lint(cell) == []


def test_a_failed_expectation_or_a_missing_terminal_message_is_a_fail(monkeypatch):
    from types import SimpleNamespace

    from yunshu_verify.executors import Fail
    from yunshu_verify.executors import stream_client_case as scc

    cell = _Cell(
        {
            "requests": [
                {
                    "id": "r1",
                    "api": "chat.completions",
                    "body": {"model": "m"},
                    "expect": [{"json": "done.reason", "eq": "completed"}],
                }
            ]
        }
    )
    ctx = SimpleNamespace(
        client=SimpleNamespace(base_url="http://127.0.0.1:1", headers={}), vars={}
    )

    async def bad(*_a, **_k):
        return [
            {
                "session": {},
                "types": ["done"],
                "text": "",
                "done": {"reason": "error"},
                "events": 1,
            }
        ]

    monkeypatch.setattr(scc, "_drive", bad)
    try:
        scc.run(cell, ctx)
        verdict = "PASS"
    except Fail:
        verdict = "FAIL"  # the "stream_client_case" kind fails a wrong terminal reason
    assert verdict == "FAIL"

    async def good(*_a, **_k):
        return [
            {
                "session": {},
                "types": ["done"],
                "text": "hi",
                "done": {"reason": "completed"},
                "events": 1,
            }
        ]

    monkeypatch.setattr(scc, "_drive", good)
    assert scc.run(cell, ctx).evidence["requests"][0]["events"] == 1
