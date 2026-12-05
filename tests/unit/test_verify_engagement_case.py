"""engagement_case against a stand-in server: a counter that rises passes, a flat one fails naming the counter."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify.executors import Ctx, Fail, engagement_case  # noqa: E402
from yunshu_verify.spec import Cell  # noqa: E402


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body, self.text = status, body, str(body)

    def json(self):
        return self._body


class Server:
    def __init__(self, bumps):
        self.counts, self.bumps, self.calls = {"old": 5}, bumps, []

    def get(self, path, **kw):
        return Resp(
            200,
            {
                "optimizations": {
                    k: {"count": v, "last_ms": None} for k, v in self.counts.items()
                }
            },
        )

    def request(self, method, path, **kw):
        self.calls.append((path, kw.get("headers")))
        for k in self.bumps:
            self.counts[k] = self.counts.get(k, 0) + 1
        return Resp(200, {})


def cell(**p):
    return Cell(
        id="c",
        covers=("x",),
        level="L1",
        kind="engagement_case",
        params={
            "request": [{"method": "POST", "path": "/v1/chat/completions", "json": {}}],
            **p,
        },
    )


def run(server, **p):
    return engagement_case.run(
        cell(**p), Ctx(client=server, vars={"model": "m", "nonce": "n"})
    )


def test_a_counter_that_rose_passes_with_before_and_after():
    out = run(Server(["one_token_greedy"]), counters=["one_token_greedy"])
    assert out.evidence["counters"]["one_token_greedy"] == {"before": 0, "after": 1}


def test_a_flat_counter_fails_and_names_it():
    with pytest.raises(Fail, match="'jump_forward' rose by 0"):
        run(Server([]), counters=["jump_forward"])


def test_unchanged_and_min_and_absolute():
    with pytest.raises(Fail, match="'old' moved"):
        run(Server(["old", "x"]), counters=["x"], unchanged=["old"])
    with pytest.raises(Fail, match="at least 3"):
        run(Server(["x"]), counters=["x"], min=3)
    assert (
        run(Server([]), counters=["old"], absolute=True).evidence["counters"]["old"][
            "after"
        ]
        == 5
    )  # counted at load


def test_concurrent_sends_every_request_and_headers_reach_the_server():
    s = Server(["x"])
    c = cell(counters=["x"], concurrent=True)
    c.params["request"] = [
        {
            "method": "POST",
            "path": "/a",
            "json": {},
            "headers": {"X-Yunshu-Cache-Store": "off"},
        },
        {"method": "POST", "path": "/b", "json": {}},
    ]
    engagement_case.run(c, Ctx(client=s, vars={"model": "m"}))
    assert (
        sorted(p for p, _ in s.calls) == ["/a", "/b"]
        and ("/a", {"X-Yunshu-Cache-Store": "off"}) in s.calls
    )


def test_an_engine_without_counters_is_a_failure():
    class Old(Server):
        def get(self, path, **kw):
            return Resp(200, {"object": "yunshu.status"})

    with pytest.raises(Fail, match="no `optimizations`"):
        run(Old([]), counters=["x"])


def test_validate_rejects_a_bad_cell():
    with pytest.raises(ValueError, match="counters"):
        engagement_case.validate(cell(counters=[]))


def test_chips_gate_the_cell_to_the_hardware_class(monkeypatch):
    srv = Server(["x"])
    monkeypatch.setattr(engagement_case, "chip_generation", lambda: "M5")
    out = engagement_case.run(cell(counters=["x"], chips=["M3"]), Ctx(client=srv))
    assert (
        out.status == "N/A"
        and "M3" in out.reasons[0]
        and "M5" in out.reasons[0]
        and not srv.calls
    )
    monkeypatch.setattr(engagement_case, "chip_generation", lambda: "M3")
    assert (
        engagement_case.run(cell(counters=["x"], chips=["M3"]), Ctx(client=srv)).status
        == "PASS"
    )
    with pytest.raises(ValueError, match="chips"):
        engagement_case.validate(cell(counters=["x"], chips=["m3x"]))


def test_expect_status_and_settle_s(monkeypatch):
    class Refuses(Server):
        def request(self, method, path, **kw):
            super().request(method, path, **kw)
            return Resp(400, {})

    c = cell(counters=["x"])
    c.params["request"][0]["expect_status"] = 400
    assert (
        engagement_case.run(
            c, Ctx(client=Refuses(["x"]), vars={"model": "m"})
        ).evidence["counters"]["x"]["after"]
        == 1
    )
    c.params["request"][0].pop("expect_status")
    with pytest.raises(Fail, match="-> 400"):  # the default stays 200
        engagement_case.run(c, Ctx(client=Refuses(["x"]), vars={"model": "m"}))
    slept = []
    monkeypatch.setattr(engagement_case.time, "sleep", slept.append)
    run(Server(["x"]), counters=["x"], settle_s=45)
    assert slept == [45.0]
    with pytest.raises(ValueError, match="settle_s"):
        engagement_case.validate(cell(counters=["x"], settle_s=0))


def test_abort_reads_one_data_line_then_drops_the_stream_and_a_dead_stream_fails():
    class Streamed:
        status_code = 200

        def __init__(self, lines):
            self.lines, self.closed = lines, False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.closed = True

        def iter_lines(self):
            return iter(self.lines)

    class Aborting(Server):
        def stream(self, method, path, **kw):
            self.calls.append((path, "stream"))
            self.last = Streamed(self.lines)
            self.counts["cancel"] = self.counts.get("cancel", 0) + 1
            return self.last

    s = Aborting([])
    s.lines = [": keepalive", 'data: {"x": 1}', 'data: {"x": 2}']
    c = cell(counters=["cancel"])
    c.params["request"] = [
        {"method": "POST", "path": "/s", "json": {"stream": True}, "abort": True}
    ]
    out = engagement_case.run(c, Ctx(client=s, vars={}))
    assert out.evidence["counters"]["cancel"] == {"before": 0, "after": 1}
    assert s.last.closed and s.calls == [("/s", "stream")]
    s.lines = [": keepalive"]
    with pytest.raises(Fail, match="ended before a data line"):
        engagement_case.run(c, Ctx(client=s, vars={}))
    with pytest.raises(ValueError, match="abort is a boolean"):
        c.params["request"][0]["abort"] = "yes"
        engagement_case.validate(c)
