"""The cell that decides whether jobs may run beside the idle model: a fake server, a real (small) job."""

import json
from types import SimpleNamespace

import psutil
import pytest

from yunshu_verify import runner
from yunshu_verify.executors import Ctx, Fail, idle_neighbour
from yunshu_verify.spec import load_cells

SMALL = {"job_gb": 0.001, "idle_s": 0.01, "grant_s": 0.5, "settle_s": 0.01}


class Server:
    def __init__(self, ttft, state="granted", post=201):
        self.ttft, self.state, self.status = list(ttft), state, post
        self.calls, self.pid = [], None

    def get(self, path):
        if path.endswith("/memory"):
            return _answer({"process": {"compressed_bytes": 5}})
        return _answer(self._lease())

    def _lease(self):
        return {"id": "l1", "state": self.state, "reason": "why", "bytes": 1, "used_bytes": 2}  # fmt: skip

    def post(self, path, json):
        self.pid = json["pid"]
        return _answer(self._lease(), self.status, "A job of 1 GiB never fits")

    def delete(self, path):
        self.calls.append(path)


def _answer(body, status=200, text=""):
    return SimpleNamespace(
        status_code=status, json=lambda: body, text=text or json.dumps(body)
    )


@pytest.fixture
def run(monkeypatch):
    def go(server, **params):
        monkeypatch.setattr(
            idle_neighbour, "_chat", lambda ctx, text: server.ttft.pop(0)
        )
        cell = SimpleNamespace(params={**SMALL, **params})
        out = idle_neighbour.run(cell, Ctx(client=server))
        assert not psutil.pid_exists(server.pid)
        return out

    return go


def test_a_fast_first_token_beside_the_job_passes(run):
    server = Server([0.3, 0.1, 0.2, 0.1])
    out = run(server)
    assert out.status == "PASS" and out.evidence["job_started"]
    assert out.evidence["lease"]["used"] == 2
    assert server.calls == ["/v1/yunshu/leases/l1"]
    assert {m["name"]: m["value"] for m in out.metrics}["ttft_beside_job"] == 200


def test_the_accident_of_12_23_fails(run):
    """The negative control of the kind "idle_neighbour"."""
    out = run(Server([0.3, 0.1, 16.6, 0.1]))
    assert out.status == "FAIL" and "16.60 s" in out.reasons[0]


@pytest.mark.parametrize("status", [201, 400])
def test_a_job_that_did_not_start_passes_and_says_so(run, status):
    out = run(Server([0.3, 0.1], state="queued", post=status), grant_s=0.01)
    assert out.status == "PASS" and out.evidence["job_started"] is False


def test_a_slow_model_or_a_broken_route_proves_nothing(run):
    assert run(Server([3.0, 2.0, 2.1, 2.0])).status == "INCONCLUSIVE"
    server = Server([0.3, 0.1], post=500)
    with pytest.raises(Fail, match="500"):
        run(server)
    assert not psutil.pid_exists(server.pid)


def test_the_served_cell_asks_for_40_gb_and_one_second():
    (cell,) = [c for c in load_cells() if c.id == "job_beside_idle_model"]
    assert (cell.params["job_gb"], cell.params["ttft_s"]) == (40, 1.0)
    # it takes 40 GB of the Mac: never part of a session nobody declared that for
    runs = lambda only: [  # noqa: E731
        c.id
        for c in runner.select(
            [cell], target="server", traits={"chat"}, tier="bringup", only=only
        ).run
    ]
    assert runs(None) == runs(["job_*"]) == []
    assert runs(["job_beside_idle_model"]) == ["job_beside_idle_model"]
    with pytest.raises(ValueError):
        idle_neighbour.validate(SimpleNamespace(params={"job_gb": 0}))
