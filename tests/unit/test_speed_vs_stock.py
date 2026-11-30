"""speed_vs_stock fails closed: wrong token counts, missing usage and incomplete streams are errors; verdict thresholds."""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "speed_vs_stock",
    Path(__file__).resolve().parents[2] / "scripts/research/speed_vs_stock.py",
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def _reps(tps, ttft=0.5):
    return [
        {"decode_tps": tps, "ttft_s": ttft, "tokens": 256, "prompt_tokens": 1000}
    ] * 3


def test_verdict_thresholds():
    st = m.summarize(_reps(100))
    assert m.verdict(st, m.summarize(_reps(96)))["verdict"] == "OK"
    assert m.verdict(st, m.summarize(_reps(94)))["verdict"] == "SLOW"
    assert m.verdict(st, m.summarize(_reps(100, 0.56)))["verdict"] == "SLOW"


def test_summarize_missing_metric():
    bad = _reps(100)
    bad[1] = dict(bad[1], ttft_s=None)
    with pytest.raises(ValueError):
        m.summarize(bad)
    with pytest.raises(ValueError):
        m.summarize(_reps(100)[:2])


def test_prompt_match_and_prompt_distinct():
    m.check_prompt_match(1000, 1040)
    with pytest.raises(ValueError):
        m.check_prompt_match(1000, 1200)
    assert m.make_prompt(1) != m.make_prompt(2)
    assert 700 <= len(m.make_prompt(1)[0]["content"].split()) <= 900


def test_timing():
    t = m.timing_from_events(0.0, [(0.5, 1), (1.5, 11)])
    assert t["ttft_s"] == 0.5 and t["decode_tps"] == 10.0
    with pytest.raises(ValueError):
        m.timing_from_events(0.0, [])


def _serve(chunks, finish=True, usage_tokens=256):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for _ in range(chunks):
                d = {"choices": [{"delta": {"content": "x"}}]}
                self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())
            if finish:
                d = {"choices": [{"delta": {}, "finish_reason": "length"}]}
                self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())
            if usage_tokens:
                u = {
                    "choices": [],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": usage_tokens},
                }
                self.wfile.write(f"data: {json.dumps(u)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _run(srv):
    try:
        return m.parse_engine_rep(
            m._post_stream(f"http://127.0.0.1:{srv.server_port}", {})
        )
    finally:
        srv.shutdown()


def test_engine_stream_ok():
    r = _run(_serve(256))
    assert r["tokens"] == 256 and r["decode_tps"] > 0 and r["prompt_tokens"] == 1000


@pytest.mark.parametrize(
    "kw",
    [
        dict(chunks=256, finish=False),
        dict(chunks=256, usage_tokens=0),
        dict(chunks=256, usage_tokens=100),
        dict(chunks=1),
    ],
)
def test_engine_stream_fails_closed(kw):
    with pytest.raises(RuntimeError):
        _run(_serve(**kw))


def test_free_rows_accept_short_but_not_tiny():
    ok = {
        "t0": 0.0,
        "events": [(0.1, 1), (1.1, 2)],
        "usage": {"prompt_tokens": 9, "completion_tokens": 220},
        "finish": "stop",
    }
    assert m.parse_engine_rep(ok, free=True)["tokens"] == 220
    with pytest.raises(RuntimeError):
        m.parse_engine_rep(ok)
    with pytest.raises(RuntimeError):
        m.parse_engine_rep(
            dict(ok, usage={"prompt_tokens": 9, "completion_tokens": 50}), free=True
        )


def test_collect_eos_scalar_and_list(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"eos_token_id": 7, "text_config": {"eos_token_id": [8, 9]}})
    )
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [7, 10]})
    )

    class Tok:
        eos_token_ids = 5
        eos_token_id = None

    assert m.collect_eos(Tok(), str(tmp_path)) == [5, 7, 8, 9, 10]


def test_code_prompt_and_round_stats():
    p = m.make_code_prompt(1)[0]["content"]
    assert "```python" in p and "def parse_user" in p and 350 <= len(p.split()) <= 700
    assert m.make_code_prompt(1) != m.make_code_prompt(2)
    log = "x round driver idle: 100 decode steps (0 pipelined), 47.5 ms in a step, 0.2 ms between steps\nround driver idle: 3 decode steps (0 pipelined), 1.0 ms in a step"
    assert m.round_stats(log) == [
        {"steps": 100, "tokens_per_step": 2.55, "ms_in_step": 47.5}
    ]
