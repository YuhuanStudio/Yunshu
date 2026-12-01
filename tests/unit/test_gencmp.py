import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "gencmp", Path(__file__).resolve().parents[2] / "scripts/research/gencmp.py"
)
gencmp = importlib.util.module_from_spec(spec)
sys.modules["gencmp"] = gencmp
spec.loader.exec_module(gencmp)


def sse(n, usage=True, done=True, finish=True):
    lines = [
        f"data: {json.dumps({'choices': [{'delta': {'content': 'w '}}]})}"
        for _ in range(n)
    ]
    if finish:
        lines.append(
            f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'length'}]})}"
        )
    if usage:
        u = {"completion_tokens": n, "prompt_tokens": 9}
        lines.append(f"data: {json.dumps({'choices': [], 'usage': u})}")
    if done:
        lines.append("data: [DONE]")
    return lines


def test_parse_ok():
    r = gencmp.parse_stream(sse(40), 0.0, clock=iter(range(1, 100)).__next__)
    assert (
        r["tokens"] == 40 and r["tokens_source"] == "usage" and r["prompt_tokens"] == 9
    )


@pytest.mark.parametrize("kw", [{"done": False}, {"finish": False}])
def test_parse_incomplete_fails(kw):
    with pytest.raises(RuntimeError):
        gencmp.parse_stream(sse(40, **kw), 0.0)


def test_chunk_fallback():
    r = gencmp.parse_stream(sse(40, usage=False), 0.0)
    assert r["tokens_source"] == "chunks" and r["tokens"] == 40


def test_prompt_distinct():
    a, b = gencmp.make_text(1, 100, 4.0), gencmp.make_text(2, 100, 4.0)
    assert a != b and len(a) >= 400


def test_pct():
    assert gencmp.pct([1, 2, 3, 4], 0.5) == 2.5


class H(BaseHTTPRequestHandler):
    n = 40

    def do_POST(self):
        self.send_response(200)
        self.end_headers()
        for line in sse(self.n):
            self.wfile.write((line + "\n\n").encode())

    def log_message(self, *a):
        pass


def _serve(n):
    H.n = n
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def test_request_and_short_output_fails():
    s = _serve(40)
    try:
        assert gencmp.request(s.server_address[1], "m", "hi", 40)["tokens"] == 40
        H.n = 5
        with pytest.raises(RuntimeError):
            gencmp.request(s.server_address[1], "m", "hi", 40)
    finally:
        s.shutdown()


def test_concurrent_cell():
    s = _serve(40)
    try:
        prompts = {"short": {f"0:{i}": "x" for i in range(8)}}
        rec = gencmp.cell_conc(s.server_address[1], "m", prompts, 0, 4)[0]
        assert rec["tokens"] == 160 and rec["lat_p95"] >= rec["lat_p50"]
    finally:
        s.shutdown()


def test_cut_takes_a_token_share_of_the_characters_and_chat_asks_two_follow_ups():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[2] / "scripts/research/gencmp.py"
    s = importlib.util.spec_from_file_location("gencmp_cut", p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    assert m._cut("x" * 1000, 100, 4.0) == "x" * 400 + m.CUT_ASK
    assert m.QUESTIONS[0] is None and all(m.QUESTIONS[1:])
