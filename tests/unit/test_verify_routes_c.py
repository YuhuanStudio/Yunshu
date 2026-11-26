"""Routes-c cells (python/yunshu_verify/specs/routes_c.toml): the shipped cells hold against the scripted routers, and
each assertion family they use fails on a seeded defect (negative controls against a fake server with state)."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from tests.support.verify_runner_support import Resp  # noqa: E402
from tests.support.wire_harness import Script, install  # noqa: E402
from yunshu_verify import runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402

SPEC = (
    Path(__file__).resolve().parents[2]
    / "python"
    / "yunshu_verify"
    / "specs"
    / "routes_c.toml"
)
RAW = tomllib.loads(SPEC.read_text())["cell"]
BG = "resp_bg1"
GONE = Resp(404, {"error": {"message": "no such response"}})


def _cell(name, **over):
    return parse_cell(name, {**RAW[name], **over}, "routes_c.toml")


def _with_step(name, index, **change):
    """The shipped cell with one step's keys replaced (a seeded defect)."""
    steps = [dict(s) for s in RAW[name]["step"]]
    steps[index] = {**steps[index], **change}
    return _cell(name, step=steps)


class Server:
    """A fake responses server: the background response polls through ``states`` and is gone after a delete."""

    def __init__(self, states=("cancelled",), cancel="cancelled", gone=GONE):
        self.states, self.cancel, self.gone = list(states), cancel, gone
        self.deleted = False

    def request(self, method, path, **kw):
        if method == "POST" and path == "/v1/responses":
            return Resp(200, {"id": BG, "status": "in_progress"})
        if method == "POST" and path == f"/v1/responses/{BG}/cancel":
            return Resp(200, {"id": BG, "status": self.cancel})
        if method == "DELETE" and path == f"/v1/responses/{BG}":
            self.deleted = True
            return Resp(200, {"id": BG, "deleted": True})
        if self.deleted:
            return self.gone
        if method == "GET" and path == f"/v1/responses/{BG}":
            return Resp(
                200,
                {
                    "id": BG,
                    "status": self.states.pop(0)
                    if len(self.states) > 1
                    else self.states[0],
                },
            )
        raise AssertionError(f"unexpected {method} {path}")

    def stream(self, method, path, **kw):
        return self.request(method, path, **kw)


def _run_cell(cell, client):
    return runner.run_cell(cell, Ctx(client=client, vars={"model": "scripted"}))[0]


def test_background_lifecycle_passes_on_a_well_formed_server():
    out = _run_cell(
        _cell("responses_background_poll"),
        Server(states=("in_progress", "in_progress", "cancelled")),
    )
    assert out.status == "PASS", out.reasons


@pytest.mark.parametrize(
    "cell, server, reason",
    [
        # the poll never reaches a terminal state before its deadline
        (
            _with_step(
                "responses_background_poll",
                2,
                poll={
                    "until": ["cancelled", "completed"],
                    "field": "status",
                    "every": 0.05,
                    "within": 0.2,
                },
            ),
            Server(states=("in_progress",)),
            "still",
        ),
        # cancel answers a state the spec does not allow
        (_cell("responses_background_poll"), Server(cancel="failed"), "'failed'"),
        # the deleted response is still retrievable
        (
            _cell("responses_background_poll"),
            Server(gone=Resp(200, {"status": "cancelled"})),
            "200",
        ),
        # the 404 of a deleted response is not the error object
        (
            _cell("responses_background_poll"),
            Server(gone=Resp(404, {"detail": "nope"})),
            "error.message",
        ),
    ],
)
def test_background_lifecycle_fails_on_a_seeded_defect(cell, server, reason):
    out = _run_cell(cell, server)
    assert out.status == "FAIL"
    assert any(reason in r for r in out.reasons), out.reasons


def test_the_lifecycle_cell_holds_against_the_scripted_routers(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["Hello", " there", "!"]))
    with client:
        out, _ = runner.run_cell(
            _cell("responses_background_poll"),
            Ctx(client=client, vars={"model": "scripted"}),
        )
    assert out.status == "PASS", out.reasons


def test_a_wrong_expectation_on_the_scripted_routers_fails(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["Hello", " there", "!"]))
    seeded = _with_step(
        "responses_background_poll",
        1,
        expect=[{"status": 200}, {"json": "status", "eq": "failed"}],
    )
    with client:
        out, _ = runner.run_cell(seeded, Ctx(client=client, vars={"model": "scripted"}))
    assert out.status == "FAIL"


class Stored:
    """A stored response that is deleted; ``gone`` answers its 404 and ``cancel_unknown`` the unknown cancel."""

    def __init__(self, gone=None, cancel_unknown=None):
        gone = gone or Resp(
            404,
            {"error": {"message": "no such response", "type": "invalid_request_error"}},
        )
        cancel_unknown = cancel_unknown or Resp(
            404,
            {"error": {"message": "no such response", "type": "invalid_request_error"}},
        )
        self.gone, self.cancel_unknown, self.deleted = gone, cancel_unknown, False

    def request(self, method, path, **kw):
        if method == "POST" and path == "/v1/responses":
            return Resp(200, {"id": "resp_s1", "status": "completed"})
        if method == "DELETE" and path == "/v1/responses/resp_s1":
            self.deleted = True
            return Resp(200, {"id": "resp_s1", "deleted": True})
        if method == "POST" and path == "/v1/responses/resp-does-not-exist/cancel":
            return self.cancel_unknown
        if self.deleted and method == "GET":
            return self.gone
        raise AssertionError(f"unexpected {method} {path}")

    def stream(self, method, path, **kw):
        return self.request(method, path, **kw)


def test_deleted_response_and_unknown_cancel_are_error_objects():
    out = _run_cell(_cell("responses_delete_gone"), Stored())
    assert out.status == "PASS", out.reasons


@pytest.mark.parametrize(
    "server, reason",
    [
        (
            Stored(gone=Resp(404, {"error": {"message": "no such response"}})),
            "error.type",
        ),  # no type in the error object
        (
            Stored(
                cancel_unknown=Resp(404, {"error": {"type": "invalid_request_error"}})
            ),
            "error.message",
        ),
        (
            Stored(gone=Resp(200, {"id": "resp_s1"})),
            "404",
        ),  # the deleted response is still served
    ],
)
def test_deleted_response_cell_fails_on_a_seeded_defect(server, reason):
    out = _run_cell(_cell("responses_delete_gone"), server)
    assert out.status == "FAIL"
    assert any(reason in r for r in out.reasons), out.reasons
