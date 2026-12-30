import importlib.util
from pathlib import Path

import pytest

from tests.support.harness_path import harness_path

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / f"scripts/research/{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cs = _load("covaudit_session")

SSE = """event: message_start
data: {"type":"message_start","message":{"usage":{"input_tokens":5,"cache_read_input_tokens":90}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t1","name":"Read"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"file_path\\": \\"src/pkg/mod_1.py\\"}"}}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}

event: message_stop
data: {"type":"message_stop"}
"""


def req(k, **kw):
    base = {
        "kind": "req",
        "req": k,
        "ended": True,
        "text": "",
        "tool_calls": [],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 100},
    }
    base.update(kw)
    return base


def test_session_extends_exactly():
    r = cs.parse_sse(SSE.splitlines())
    b1 = cs.first_body(2, "m")
    b2 = cs.next_body(b1, r, 1, 100)
    assert b2["messages"][:1] == b1["messages"]
    assert b2["messages"][1]["content"][-1]["id"] == "t1"
    assert b2["messages"][2]["content"][0]["tool_use_id"] == "t1"
    assert cs.needle(1) in b2["messages"][2]["content"][0]["content"]
    # no usable tool call: scripted call keeps the session going
    b2b = cs.next_body(b1, dict(r, tool_calls=[]), 1, 100)
    assert b2b["messages"][1]["content"][-1]["input"]["file_path"] == cs.path_of(1)


def test_parse_sse_bytes_and_usage():
    r = cs.parse_sse(SSE.splitlines())
    assert r["ended"] and r["tool_calls"][0]["input"]["file_path"].endswith("mod_1.py")
    assert cs.total_prompt(r["usage"]) == 95
    assert (
        cs.parse_sse([x.encode() + b"\n" for x in SSE.splitlines()]) == r
    )  # urllib yields bytes


def test_judge_pass_and_failures():
    def call(k):
        return [
            {
                "name": "Read",
                "id": "x",
                "input": {"file_path": cs.path_of(k)},
                "raw": "",
            }
        ]

    final = req(
        3,
        text="CODES: " + " ".join(cs.needle(i) for i in (1, 2)),
        stop_reason="end_turn",
        usage={"input_tokens": 10, "cache_read_input_tokens": 190},
    )
    rows = [
        req(1, tool_calls=call(1), usage={"input_tokens": 200}),
        req(
            2,
            tool_calls=call(2),
            usage={"input_tokens": 20, "cache_read_input_tokens": 190},
        ),
        final,
    ]
    assert cs.judge_rows(rows, 2) == []
    bad = cs.judge_rows(
        [
            rows[0],
            dict(
                rows[1],
                tool_calls=[{"name": "Read", "id": "x", "input": None, "raw": "{"}],
            ),
            final,
        ],
        2,
    )
    assert any("no valid Read" in b for b in bad)
    assert any(
        "needles missing" in b
        for b in cs.judge_rows(rows[:2] + [dict(final, text="CODES: nothing")], 2)
    )
    assert any(
        "cached 50" in b
        for b in cs.judge_rows(
            [
                rows[0],
                dict(
                    rows[1], usage={"input_tokens": 150, "cache_read_input_tokens": 50}
                ),
                final,
            ],
            2,
        )
    )
    assert cs.judge_rows([], 2) == ["no request rows"]
    assert cs.judge_rows(rows[:2] + [dict(final, ended=False)], 2)


def test_compare():
    x = req(1, text="a")
    assert cs.compare_rows([x], [dict(x)]) == []
    assert cs.compare_rows([x], [dict(x, text="b")])
    assert cs.compare_rows([x], [req(2)]) == ["no common requests"]


def test_restart_judge():
    def r(cached, text=None):
        return {
            "ended": True,
            "text": text or cs.needle(1),
            "usage": {"input_tokens": 100 - cached, "cache_read_input_tokens": cached},
        }

    assert cs.judge_restart(r(0), r(99), r(90), True, 1) == []
    assert len(cs.judge_restart(r(0), r(99), r(10), False, 1)) == 2
    assert any(
        "differs" in b
        for b in cs.judge_restart(r(0), r(99, "x" + cs.needle(1)), r(90), True, 1)
    )


def test_conc_judge():
    cc = _load("covaudit_conc")
    reqs = cc.make_requests(50, 50, "m")
    checks = {n: v[1] for n, v in reqs.items()}
    ok = {"text": "391", "tool_calls": [], "finish": "stop"}
    solo = {"short": ok}
    assert cc.judge({"solo": solo, "c2": {"short": dict(ok)}}, checks) == []
    bad = cc.judge({"solo": solo, "c2": {"short": dict(ok, text="391 ")}}, checks)
    assert any("differs from solo" in b for b in bad)
    assert cc.judge({"solo": solo, "c2": {"short": {"error": "x"}}}, checks)
    assert cc.judge({"solo": {}, "c2": {}}, checks) == ["no solo phase"]
    assert checks["json"]({"text": '{"answer": 17}'})


def test_stock_judge():
    m = _load("covaudit_stock")
    t = f"The code is {m.needle(5)} and more words follow here."
    assert m.judge(t, t, 10, False) == []
    assert m.judge(t, t, 500, False)  # identical but too short to mean anything
    assert m.judge(t, t[:-3] + "xyz", 30, False) == []
    assert m.judge(t, "The code is " + m.needle(5) + " other", 60, False)
    assert m.judge("", t, 10, False)
    assert m.judge("nothing", t, 10, False)


def test_orphans_summarize():
    m = _load("covaudit_orphans")
    assert m.summarize(0, "a\nPASS\n").startswith("rc=0 | PASS")
    assert m.summarize(None, "").startswith("TIMEOUT")
    assert all(
        (m.ROOT / "scripts/verify" / f"verify_{n}.py").exists() for n in m.DEFAULT
    )


def test_gate_runs_agent_sessions():
    # source-scan: release gate wiring is shell text (scripts/release/gate.sh needs the M5 GPU to run); the stage lists are imported
    import sys

    sys.path.insert(0, str(ROOT / "python"))
    from yunshu_verify import gate

    assert "agent-sessions" in gate.GATE_STAGES
    assert "agent-sessions" in gate.DEFAULT_STAGES
    sh = (ROOT / "scripts/release/gate.sh").read_text()
    assert "has agent-sessions" in sh
    for script in (
        "covaudit_session.py",
        "covaudit_conc.py",
        "covaudit_stock.py",
    ):
        assert script in sh and (harness_path() / script).exists()


def test_wire_renderings_and_parsers():
    w = _load("covaudit_wire")
    b1 = cs.first_body(2, "m")
    reply = cs.parse_sse(SSE.splitlines())
    b2 = cs.next_body(b1, reply, 1, 50)
    chat = w.to_chat(b2)
    roles = [m["role"] for m in chat["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert chat["messages"][2]["tool_calls"][0]["id"] == "t1"
    assert chat["messages"][3]["tool_call_id"] == "t1"
    rsp = w.to_responses(b2)
    assert [i["type"] for i in rsp["input"]] == [
        "message",
        "function_call",
        "function_call_output",
    ]
    assert rsp["input"][2]["call_id"] == "t1"

    chat_sse = [
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"Read","arguments":"{\\"file_path\\": "}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"src/pkg/mod_1.py\\"}"}}]},"finish_reason":"tool_calls"}]}',
        'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":90}}}',
        "data: [DONE]",
    ]
    r = w.parse_chat_sse([x.encode() for x in chat_sse])
    assert r["ended"] and r["stop_reason"] == "tool_use"
    assert r["tool_calls"][0]["input"] == {"file_path": "src/pkg/mod_1.py"}
    assert (
        r["usage"]["cache_read_input_tokens"] == 90 and r["usage"]["input_tokens"] == 10
    )

    resp_sse = [
        'data: {"type":"response.output_item.added","item":{"type":"function_call","id":"i1","call_id":"c9","name":"Read","arguments":""}}',
        'data: {"type":"response.function_call_arguments.delta","item_id":"i1","delta":"{\\"file_path\\": \\"src/pkg/mod_2.py\\"}"}',
        'data: {"type":"response.completed","response":{"output":[{"type":"function_call"}],"usage":{"input_tokens":50,"output_tokens":4,"input_tokens_details":{"cached_tokens":40}}}}',
    ]
    r = w.parse_responses_sse(resp_sse)
    assert r["ended"] and r["stop_reason"] == "tool_use"
    assert r["tool_calls"][0]["id"] == "c9" and r["tool_calls"][0]["input"][
        "file_path"
    ].endswith("mod_2.py")
    assert r["usage"]["cache_read_input_tokens"] == 40
    # an incomplete chat stream (no [DONE] / finish) is not "ended"
    assert not w.parse_chat_sse(chat_sse[:1])["ended"]


def test_hol_judge_and_stream_fold():
    h = _load("covaudit_hol")
    ok_call = [{"name": "get_weather", "args": '{"city": "Taipei", "days": 3}'}]
    short = {"ttft_s": 1.0, "total_s": 2.0, "text": "", "calls": ok_call, "done": True}
    rep = {
        "doc": 40,
        "solo": short,
        "short": short,
        "long": {
            "text": cs.needle(40),
            "done": True,
            "ttft_s": 1,
            "total_s": 5,
            "calls": [],
        },
    }
    assert h.judge({"a": [rep]}) == []
    bad = dict(rep, short=dict(short, calls=[], ttft_s=None))
    assert len(h.judge({"a": [bad]})) == 3
    assert h.judge({"a": [dict(rep, short=dict(short, text="x"))]})
    other = dict(rep["long"], text=cs.needle(40) + "!")
    assert h.judge({"a": [dict(rep, solo_long=other)]})
    assert h.judge({"a": [dict(rep, solo_long=rep["long"])]}) == []
    assert h.judge({"a": [dict(rep, long=dict(rep["long"], text="x"))]})
    assert h.judge({"a": []}) == ["a: no reps"]


def test_server_failure_detection_and_timeout(tmp_path):
    line = "2026 ERROR yunshu_gateway.main: FATAL: model 'x' load failed: [Errno 2] ple-store.json"
    assert "load failed" in cs.load_failure("INFO ok\n" + line + "\nINFO next")
    assert cs.load_failure("INFO ok\nGET /v1/models 200") is None
    # a warning with exc_info=True prints a traceback that does not mean the model failed to load
    warned = (
        "2026-12-28 19:31:03,368 WARNING yunshu_engine.media_probe: media prefix probe failed\n"
        "Traceback (most recent call last):\n"
        '  File "m.py", line 1, in probe\n'
        "ValueError: no media placeholders in the probe prompt\n"
        "2026-12-28 19:31:03,560 INFO yunshu_engine.engine: Startup complete"
    )
    assert cs.load_failure(warned) is None
    assert "FATAL" in cs.load_failure(
        warned.replace(
            "WARNING yunshu_engine.media_probe: media prefix probe failed",
            "ERROR yunshu_gateway.lifespan: FATAL: model 'x' load failed: boom",
        )
    )
    # an uncaught crash on stderr, with no log line before it, still reads as a failure
    assert "Traceback" in cs.load_failure(
        "Uvicorn running on http://127.0.0.1:8000\nTraceback (most recent call last):"
    )
    assert cs.load_timeout(str(tmp_path / "missing")) == 90
    (tmp_path / "a.safetensors").write_bytes(b"x" * 1024)
    assert cs.load_timeout(str(tmp_path)) > 90


def test_arms_expect():
    m = _load("covaudit_arms")
    want = m.parse_expect("base=FAIL,fix=PASS")
    assert m.check_expect({"base": "FAIL", "fix": "PASS"}, want) == (True, [])
    ok, why = m.check_expect({"base": "FAIL", "fix": "FAIL"}, want)
    assert not ok and "fix: got FAIL" in why[0]
    assert not m.check_expect({"base": "ERROR(2)", "fix": "PASS"}, want)[0]
    assert not m.check_expect({"base": "FAIL"}, want)[0]
    assert not m.check_expect({"base": "FAIL", "fix": "PASS", "x": "PASS"}, want)[0]


def _time_wait_port():
    """A 127.0.0.1 port left in TIME_WAIT: the server side closes the connection first."""
    import socket

    lsn = socket.socket()
    lsn.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lsn.bind(("127.0.0.1", 0))
    lsn.listen(1)
    port = lsn.getsockname()[1]
    cli = socket.create_connection(("127.0.0.1", port))
    conn, _ = lsn.accept()
    conn.close()  # server closes first -> TIME_WAIT on the server's port
    cli.recv(1)
    cli.close()
    lsn.close()
    return port


def test_port_bindable_accepts_time_wait_rejects_listener():
    import socket

    port = _time_wait_port()
    # the old probe (no SO_REUSEADDR) called this port taken
    with socket.socket() as plain:
        try:
            plain.bind(("127.0.0.1", port))
            old_ok = True
        except OSError:
            old_ok = False
    assert not old_ok
    assert cs.port_bindable(port)

    with socket.socket() as live:
        live.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        live.bind(("127.0.0.1", 0))
        live.listen(1)
        assert not cs.port_bindable(live.getsockname()[1])


class _FakeProc:
    def __init__(self, rc):
        self._rc = rc
        self.returncode = rc

    def poll(self):
        return self._rc


def test_server_retries_next_port_after_losing_a_bind_race(tmp_path, monkeypatch):
    """2026-10-07 release gate: a preempted gpuq job's server bound 18990 after our probe found it
    free; ours exited with 'address already in use' and the stage failed. It must move on."""
    launches = []
    ports = iter([18990, 18991])
    monkeypatch.setattr(cs, "free_port", lambda skip=frozenset(): next(ports))

    def fake_popen(cmd, stdout, **kw):
        port = int(cmd[cmd.index("--port") + 1])
        launches.append(port)
        if port == 18990:
            stdout.write(b"ERROR: [Errno 48] address already in use\n")
            return _FakeProc(3)
        return _FakeProc(None)

    monkeypatch.setattr(cs.subprocess, "Popen", fake_popen)

    class _Resp:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self.body

    def fake_urlopen(req, timeout=3):
        url = req if isinstance(req, str) else req.full_url
        assert ":18991/" in url, url
        if url.endswith("/health/ready"):
            return _Resp(b'{"ready": true}')
        return _Resp(b'{"data": [{"id": "m"}]}')

    monkeypatch.setattr(cs.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(cs.json, "load", lambda r: __import__("json").loads(r.read()))
    srv = cs.Srv("/m", None, tmp_path / "home", tmp_path / "srv.log")
    srv.wait_ready(timeout=5)
    assert launches == [18990, 18991]
    assert srv.port == 18991 and srv.model_id == "m"


def test_server_does_not_retry_other_exits(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(cs, "free_port", lambda skip=frozenset(): 18990)
    monkeypatch.setattr(
        cs.subprocess,
        "Popen",
        lambda cmd, stdout, **kw: (stdout.write(b"boom\n"), _FakeProc(1))[1],
    )
    srv = cs.Srv("/m", None, tmp_path / "home", tmp_path / "srv.log")
    with pytest.raises(RuntimeError, match="server exited rc=1"):
        srv.wait_ready(timeout=5)


@pytest.mark.parametrize(
    "historical_pause,ready", [(0.0, True), (100.0, True), (0.0, False)]
)
def test_readiness_excludes_gpuq_preemption(
    tmp_path, monkeypatch, historical_pause, ready
):
    from types import SimpleNamespace

    now = [0.0]
    calls = []

    def sleep(seconds):
        now[0] += seconds + (300 if not now[0] else 0)

    monkeypatch.setattr(
        cs, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)
    )
    monkeypatch.setattr(
        cs,
        "total_paused",
        lambda: historical_pause + (300 if now[0] else 0),
        raising=False,
    )

    class Resp:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self.body

    def urlopen(url, timeout):
        url = url if isinstance(url, str) else url.full_url
        calls.append(url)
        if url.endswith("/health/ready"):
            return Resp(b'{"ready": true}' if now[0] and ready else b'{"ready": false}')
        return Resp(b'{"data": [{"id": "loaded"}]}')

    monkeypatch.setattr(cs.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(cs.json, "load", lambda r: __import__("json").loads(r.read()))
    srv = cs.Srv.__new__(cs.Srv)
    srv.proc, srv.url, srv.token = _FakeProc(None), "http://fake", None
    srv.model_path = "/missing"
    srv.log_tail = lambda *args: ""
    if ready:
        srv.wait_ready(timeout=5)
        assert srv.model_id == "loaded" and len(calls) == 4
    else:
        killed = []
        srv.kill = lambda: killed.append(True)
        with pytest.raises(RuntimeError, match="not ready"):
            srv.wait_ready(timeout=5)
        assert len(calls) == 6 and now[0] == 306
        # m3sweep 12-05: a server that never became ready held a port of the sweep's lane after its job ended
        assert killed == [True]


def test_readiness_rejects_unreadable_pause_history(monkeypatch):
    monkeypatch.setattr(cs, "total_paused", lambda: float("nan"), raising=False)
    srv = cs.Srv.__new__(cs.Srv)
    with pytest.raises(RuntimeError, match="pause"):
        srv.wait_ready(timeout=5)
