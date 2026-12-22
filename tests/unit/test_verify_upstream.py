"""Field arithmetic in expectations, the scripted upstreams of http_case, and their negative controls.

No model and no GPU. The fake upstreams listen on 127.0.0.1 ports 18990-18999 in this process, exactly as a cell's
executor runs them; a request the "gateway" makes to one of them is a real socket call. Every rule has a known-bad input
that must FAIL, so a check that cannot fail is caught here.
"""

from __future__ import annotations

import json
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors  # noqa: E402
from yunshu_verify import expect as ex  # noqa: E402
from yunshu_verify.executors import Ctx, Fail  # noqa: E402
from yunshu_verify.executors import _fake_upstream as fake  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402

# ── field arithmetic ─────────────────────────────────────────────────────────────────────────────

BODY = {
    "usage": {"prompt_tokens": 120, "cached_tokens": 96, "input_tokens": 100},
    "uncached": 24,
    "n": 3,
    "m": 4,
    "zero": 0,
    "word": "x",
}


def chk(exp, body=BODY):
    return ex.check(exp, 200, {}, body, "")


ARITH_CASES = [  # (expectation, holds on BODY, fails on BODY)
    ({"json": "usage.prompt_tokens", "gte_path": "usage.cached_tokens"}, True, False),
    ({"json": "usage.cached_tokens", "lte_path": "usage.prompt_tokens"}, True, False),
    ({"json": "usage.prompt_tokens", "eq_path": "usage.prompt_tokens"}, True, False),
    ({"json": "usage.cached_tokens", "eq_path": "usage.input_tokens"}, False, True),
    ({"json": "usage.cached_tokens", "gte_path": "usage.prompt_tokens"}, False, True),
    ({"json": "usage.prompt_tokens", "lte_path": "usage.cached_tokens"}, False, True),
    (
        {"json": "n", "eq_diff": ["usage.prompt_tokens", "usage.cached_tokens"]},
        False,
        True,
    ),
    (
        {"json": "usage.prompt_tokens", "eq_diff": ["usage.input_tokens", "n"]},
        False,
        True,
    ),
    (
        {"json": "usage.prompt_tokens", "eq_diff": ["usage.cached_tokens", "n"]},
        False,
        True,
    ),
    ({"json": "n", "eq_diff": ["m", "m"]}, False, True),
    (
        {
            "json": "usage.prompt_tokens",
            "ratio_between": [1.2, 1.3],
            "over": "usage.input_tokens",
        },
        True,
        False,
    ),
    (
        {
            "json": "usage.cached_tokens",
            "ratio_between": [0.8, 1.0],
            "over": "usage.prompt_tokens",
        },
        True,
        False,
    ),
    (
        {"json": "uncached", "eq_diff": ["usage.prompt_tokens", "usage.cached_tokens"]},
        True,
        False,
    ),
    (
        {
            "json": "usage.cached_tokens",
            "ratio_between": [0.99, 1.0],
            "over": "usage.prompt_tokens",
        },
        False,
        True,
    ),
    (
        {"json": "usage.cached_tokens", "ratio_between": [0, 1], "over": "zero"},
        False,
        True,
    ),  # divisor zero is a failure
]


@pytest.mark.parametrize(
    ("exp", "holds", "fails"), ARITH_CASES, ids=[json.dumps(c[0]) for c in ARITH_CASES]
)
def test_field_arithmetic_holds_and_fails_as_written(exp, holds, fails):
    assert (chk(exp) is None) is holds
    assert (chk(exp) is not None) is fails


def test_every_arithmetic_operator_has_a_case():
    used = {k for e, *_ in ARITH_CASES for k in e if k in ex.ARITH}
    assert used == set(ex.ARITH), (
        f"arithmetic operators without a negative control: {set(ex.ARITH) - used}"
    )


def test_arithmetic_failure_says_what_was_compared():
    assert "is not usage.input_tokens" in chk(
        {"json": "usage.cached_tokens", "eq_path": "usage.input_tokens"}
    )
    assert "is not usage.cached_tokens - usage.prompt_tokens" in chk(
        {"json": "n", "eq_diff": ["usage.cached_tokens", "usage.prompt_tokens"]}
    )
    assert "outside [0.99, 1.0]" in chk(
        {
            "json": "usage.cached_tokens",
            "ratio_between": [0.99, 1.0],
            "over": "usage.prompt_tokens",
        }
    )
    assert "is absent" in chk({"json": "usage.nope", "gte_path": "usage.cached_tokens"})
    assert "must both be numbers" in chk({"json": "word", "gte_path": "n"})


MALFORMED_ARITH = [
    {"json": "a", "gte_path": ""},
    {"json": "a", "eq_diff": ["only_one"]},
    {"json": "a", "ratio_between": [1, 0], "over": "b"},  # lo above hi
    {"json": "a", "ratio_between": [0.5, 1.0]},  # no divisor
    {"json": "a", "over": "b"},  # divisor without ratio_between
    {"status": 200, "gte_path": "a"},  # arithmetic on the status subject
    {"json": "a", "ratio_between": ["x", 1], "over": "b"},
]


@pytest.mark.parametrize(
    "bad", MALFORMED_ARITH, ids=[str(i) for i in range(len(MALFORMED_ARITH))]
)
def test_malformed_arithmetic_is_rejected_when_loaded(bad):
    with pytest.raises(ValueError):
        ex.validate(bad, "t")


# ── the scripted upstreams ───────────────────────────────────────────────────────────────────────


class Reply:
    def __init__(self, status_code=200, body=None, text=None, headers=None):
        self.status_code = status_code
        self._body = body
        self.text = text if text is not None else json.dumps(body)
        self.headers = headers or {"content-type": "application/json"}

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


class Gateway:
    """Stands in for the gateway under test: POST /fetch makes the outbound call the body names, as a real gateway would."""

    def __init__(self, reply_status=200, extra_calls=()):
        self.calls = []
        self.reply_status = reply_status
        self.extra_calls = list(extra_calls)

    def request(self, method, path, **kw):
        self.calls.append((method, path))
        if path == "/fetch":
            body = urllib.request.urlopen(kw["json"]["url"], timeout=5).read()
            return Reply(self.reply_status, {"bytes": len(body)})
        return Reply(404, {"error": "no route"})

    def stream(self, method, path, **kw):
        return self.request(method, path, **kw)


def _cell(steps, upstream):
    params = {
        "level": "L1",
        "covers": ["route:GET /x"],
        "kind": "http_case",
        "target": ["inproc"],
        "step": steps,
    }
    if upstream is not None:
        params["upstream"] = upstream
    return parse_cell("c", params, "t.toml")


upcell = _cell


def page_upstream(name="page", port=None, routes=None):
    up = {
        "name": name,
        "routes": routes
        or [
            {
                "method": "GET",
                "path": "/page",
                "text": "<p>SECRET</p>",
                "content_type": "text/html",
            }
        ],
    }
    if port is not None:
        up["port"] = port
    return up


def run_cell(cell, gateway):
    return executors.executor("http_case")(cell, Ctx(client=gateway))


def test_a_fake_upstream_answers_its_routes_and_records_them():
    up = fake.start(
        {
            "name": "u",
            "routes": [
                {"method": "GET", "path": "/j", "json": {"a": 1}},
                {
                    "method": "GET",
                    "path": "/t",
                    "text": "hi",
                    "content_type": "text/plain",
                    "status": 201,
                },
                {"method": "GET", "path": "/s", "sse": [{"x": 1}, "raw"]},
                {
                    "method": "POST",
                    "path": "/mcp",
                    "rpc": "tools/list",
                    "result": {"tools": []},
                },
                {
                    "method": "POST",
                    "path": "/mcp",
                    "rpc": "tools/call",
                    "error": {"code": -1, "message": "no"},
                },
            ],
        }
    )
    try:
        assert 18990 <= up.port <= 18999 and up.url == f"http://127.0.0.1:{up.port}"
        assert json.loads(urllib.request.urlopen(up.url + "/j").read()) == {"a": 1}
        assert urllib.request.urlopen(up.url + "/t").status == 201
        sse = urllib.request.urlopen(up.url + "/s").read().decode()
        assert sse == 'data: {"x": 1}\n\ndata: raw\n\ndata: [DONE]\n\n'
        body = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/list"}).encode()
        req = urllib.request.Request(up.url + "/mcp", data=body, method="POST")
        assert json.loads(urllib.request.urlopen(req).read()) == {
            "jsonrpc": "2.0",
            "id": 7,
            "result": {"tools": []},
        }
        body = json.dumps({"jsonrpc": "2.0", "id": 8, "method": "tools/call"}).encode()
        req = urllib.request.Request(up.url + "/mcp", data=body, method="POST")
        assert json.loads(urllib.request.urlopen(req).read())["error"]["code"] == -1
        assert up.count("/j", "GET") == 1 and up.count("/mcp") == 2
        with pytest.raises(urllib.error.HTTPError) as miss:
            urllib.request.urlopen(up.url + "/nope")
        assert (
            miss.value.code == 404 and up.count("/nope") == 1
        )  # an unmatched request is still recorded
    finally:
        fake.stop(up)


def _bind_zero() -> int:
    """A kernel-assigned port that is free right now: bind 0, read it back, release it. The
    18990-18999 band is shared with other workers' scans, other agents' servers and the console's
    browser suite, so the scan-then-use pattern there has a real contention window: the rebind
    after the executor stopped got EADDRINUSE twice in six full-suite runs (12-14, 12-16) while
    the test passed 47/47 alone. start() binds whatever port a spec names (the band is checked by
    the spec lint at load time, not here), so an ephemeral port is usable."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_a_fake_upstream_is_stopped_and_its_port_is_free_again():
    # another process of a busy host may take the port in between, but not three times; a port the
    # executor kept fails every time
    refused = []
    for _ in range(3):
        port = _bind_zero()
        with fake.serving([page_upstream(port=port)]) as ups:
            assert ups["page"].port == port
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))  # the executor released it
                return
            except OSError as exc:
                refused.append(exc)
    pytest.fail(f"the port stays taken: {refused}")


def test_a_port_held_by_another_run_is_infra_not_a_pass():
    s = socket.socket()
    s.bind(
        ("127.0.0.1", 0)
    )  # hold the kernel-assigned port for the whole check: no scan gap
    port = s.getsockname()[1]
    s.listen(1)
    try:
        with pytest.raises(RuntimeError, match=f"{port} is not free"):
            with fake.serving([page_upstream(port=port)]):
                pass
    finally:
        s.close()


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [{"name": "a", "routes": []}],
        [{"name": "a b", "routes": [{"method": "GET", "path": "/", "text": "x"}]}],
        [
            {
                "name": "a",
                "port": 8080,
                "routes": [{"method": "GET", "path": "/", "text": "x"}],
            }
        ],  # outside 18990-18999
        [{"name": "a", "routes": [{"method": "GET", "path": "/"}]}],  # no body
        [
            {
                "name": "a",
                "routes": [{"method": "GET", "path": "/", "json": {}, "text": "x"}],
            }
        ],  # two bodies
        [
            {
                "name": "a",
                "routes": [
                    {
                        "method": "GET",
                        "path": "/",
                        "rpc": "x",
                        "result": {},
                        "error": {},
                    }
                ],
            }
        ],
        [
            {
                "name": "a",
                "routes": [{"method": "GET", "path": "/", "text": "x", "status": 999}],
            }
        ],
        [
            {
                "name": "a",
                "routes": [{"method": "GET", "path": "/", "text": "x", "delay_s": -1}],
            }
        ],
        [
            {"name": "a", "routes": [{"method": "GET", "path": "/", "text": "x"}]},
            {"name": "a", "routes": [{"method": "GET", "path": "/", "text": "x"}]},
        ],
    ],
)
def test_malformed_upstreams_are_rejected_when_loaded(bad):
    with pytest.raises(ValueError):
        fake.validate(bad, "t")


def test_upstream_saw_naming_an_undeclared_upstream_fails_the_lint():
    with pytest.raises(ValueError, match="no upstream declares"):
        _cell_lint(
            [
                {
                    "method": "GET",
                    "path": "/x",
                    "expect": [{"status": 200}],
                    "upstream_saw": [{"name": "ghost", "path": "/page", "count": 0}],
                }
            ],
            [page_upstream()],
        )


def test_upstream_saw_without_any_upstream_fails_the_lint():
    with pytest.raises(ValueError, match="needs an upstream list"):
        _cell_lint(
            [
                {
                    "method": "GET",
                    "path": "/x",
                    "expect": [{"status": 200}],
                    "upstream_saw": [{"name": "page", "path": "/page", "count": 0}],
                }
            ],
            None,
        )


def _cell_lint(steps, upstream):
    problems = executors.lint(_cell(steps, upstream))
    if problems:
        raise ValueError(problems[0])


# ── http_case with upstreams: the outbound calls the gateway makes are checked ───────────────────


def test_a_step_reaches_its_upstream_through_the_variable_and_the_call_is_counted():
    cell = upcell(
        [
            {
                "method": "POST",
                "path": "/fetch",
                "json": {"url": "${upstream.page}/page"},
                "expect": [{"status": 200}, {"json": "bytes", "gte": 1}],
                "upstream_saw": [{"name": "page", "path": "/page", "count": 1}],
            }
        ],
        [page_upstream()],
    )
    out = run_cell(cell, Gateway())
    assert out.status == "PASS" and out.evidence["upstream_requests"] == {"page": 1}


def test_an_outbound_call_the_gateway_must_not_make_fails_the_cell():  # negative control: the SSRF guard is missing
    cell = upcell(
        [
            {
                "method": "POST",
                "path": "/fetch",
                "json": {"url": "${upstream.page}/page"},
                "expect": [{"status": 200}],
                "upstream_saw": [{"name": "page", "path": "/page", "count": 0}],
            }
        ],
        [page_upstream()],
    )
    with pytest.raises(
        Fail, match="upstream page saw 1 request\\(s\\) to /page, expected exactly 0"
    ):
        run_cell(cell, Gateway())


def test_a_guard_that_works_leaves_the_upstream_untouched_and_passes():
    cell = upcell(
        [
            {
                "method": "POST",
                "path": "/fetch",
                "json": {"url": "${upstream.page}/page"},
                "expect": [{"status": 200}],
                "upstream_saw": [{"name": "page", "path": "/page", "count": 0}],
            }
        ],
        [page_upstream()],
    )

    # the gateway refuses the fetch without calling out: the step answers 200 with no request recorded
    class Refusing(Gateway):
        def request(self, method, path, **kw):
            self.calls.append((method, path))
            return Reply(200, {"bytes": 0})

    assert run_cell(cell, Refusing()).status == "PASS"


@pytest.mark.parametrize(
    ("saw", "fragment"),
    [
        ({"name": "page", "path": "/page", "min": 2}, "at least 2"),
        ({"name": "page", "path": "/page", "max": 0}, "at most 0"),
        (
            {"name": "page", "path": "/page", "count": 1, "method": "POST"},
            "saw 0 request",
        ),
    ],
)
def test_upstream_saw_bounds_fail_with_what_was_seen(
    saw, fragment
):  # negative controls
    cell = upcell(
        [
            {
                "method": "POST",
                "path": "/fetch",
                "json": {"url": "${upstream.page}/page"},
                "expect": [{"status": 200}],
                "upstream_saw": [saw],
            }
        ],
        [page_upstream()],
    )
    with pytest.raises(Fail, match=fragment):
        run_cell(cell, Gateway())


def test_an_unknown_upstream_variable_fails_the_step():
    cell = upcell(
        [
            {
                "method": "POST",
                "path": "/fetch",
                "json": {"url": "${upstream.nope}"},
                "expect": [{"status": 200}],
            }
        ],
        [page_upstream()],
    )
    with pytest.raises(Fail, match="never saved"):
        run_cell(cell, Gateway())


def test_a_fixed_port_is_the_url_a_server_setting_names():
    import socket

    # a fixed port the cell names; picked free at run time so parallel workers (m3run -n 12) never collide on it
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    cell = upcell(
        [
            {
                "method": "POST",
                "path": "/fetch",
                "json": {"url": f"http://127.0.0.1:{port}/page"},
                "expect": [{"status": 200}],
                "upstream_saw": [{"name": "page", "path": "/page", "min": 1}],
            }
        ],
        [page_upstream(port=port)],
    )
    assert run_cell(cell, Gateway()).status == "PASS"
