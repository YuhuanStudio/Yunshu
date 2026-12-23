"""``yunshu top``: the feed, the derived numbers, the frame and the keys, against a fake server over real HTTP (no GPU)."""

from __future__ import annotations

import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest
from typer.testing import CliRunner

from yunshu_cli import app

top_cmd = importlib.import_module("yunshu_cli.top")
from yunshu_cli import top_data
from yunshu_cli.top_view import ViewState, frame_text, render, sparkline

GIB = 2**30
runner = CliRunner()


def _status() -> dict:
    reqs = [
        {
            "request_id": "req-decode-1",
            "elapsed_s": 31.2,
            "phase": "decode",
            "model": "qwen3.8-27b",
            "path": "/v1/chat/completions",
            "stream": True,
            "prompt_tokens": 12000,
            "cached_tokens": 11800,
            "completion_tokens": 410,
            "tokens_per_second": 52.4,
            "offsets_ms": {
                "arrive": 0.0,
                "admit": 3.0,
                "prefill_start": 5.0,
                "first_token": 420.0,
            },
        },
        {
            "request_id": "req-prefill-2",
            "elapsed_s": 4.5,
            "phase": "prefill",
            "model": "qwen3.8-27b",
            "path": "/v1/messages",
            "stream": True,
            "prompt_tokens": 90000,
            "cached_tokens": 0,
            "percent": 37.0,
            "processed_tokens": 33000,
            "tokens_per_second": 1200.0,
            "eta_s": 47.0,
            "offsets_ms": {"arrive": 0.0, "admit": 2.0, "first_token": None},
        },
        {
            "request_id": "req-queued-3",
            "elapsed_s": 1.0,
            "phase": "queued",
            "model": "qwen3.8-27b",
            "path": "/v1/responses",
            "stream": False,
            "prompt_tokens": 800,
            "cached_tokens": 0,
            "queue_position": 0,
        },
    ]
    return {
        "object": "yunshu.status",
        "version": "0.1.4",
        "state": "running",
        "uptime_s": 7322.0,
        "observe": False,
        "models": [
            {
                "id": "qwen3.8-27b",
                "kind": "vlm",
                "loaded": True,
                "loading": False,
                "pinned": True,
                "size_bytes": 16 * GIB,
                "idle_s": 0.4,
                "error": None,
            },
            {
                "id": "qwen2.5-3b",
                "kind": "llm",
                "loaded": False,
                "loading": False,
                "pinned": False,
                "size_bytes": 2 * GIB,
                "idle_s": None,
                "error": None,
            },
        ],
        "requests": {
            "active": 3,
            "queued": 1,
            "prefill": 1,
            "decode": 1,
            "items": reqs,
        },
        "gpu": {"qwen3.8-27b": {"round_driver": {"idle_fraction": 0.12}}},
        "throughput": {
            "window_s": 60,
            "requests": 9,
            "prompt_tokens": 100000,
            "completion_tokens": 5400,
            "live_decode_tps": 52.4,
            "cold_prefill_tps": 1180.0,
            "window_decode_tps": 55.0,
        },
    }


def _memory() -> dict:
    return {
        "total_bytes": 128 * GIB,
        "mlx": {"active_bytes": 41 * GIB},
        "process": {"footprint_bytes": 43 * GIB},
        "host": {"pressure_level": "normal", "swap_used_gb": 0.0},
        "owners": [
            {"kind": "weights", "id": "qwen3.8-27b", "bytes": 16 * GIB},
            {"kind": "drafter_weights", "id": "qwen3.8-27b", "bytes": 1 * GIB},
            {"kind": "apc_ram", "id": "qwen3.8-27b", "bytes": 3 * GIB},
            {"kind": "live_kv", "id": None, "bytes": None},
            {"kind": "mlx_cache", "id": None, "bytes": 2 * GIB},
            {"kind": "other", "id": None, "bytes": 19 * GIB},
        ],
        "storage_tiers": [
            {
                "model": "qwen3.8-27b",
                "tier": "ssd",
                "used_bytes": 12 * GIB,
                "cap_bytes": 200 * GIB,
            }
        ],
        "admission": {"admit": 52, "hold": 1, "refuse": 0},
        "idle": {"trims": 3, "collections": 2},
        "limits": {"apc_max_bytes": 8 * GIB},
    }


def _recent(after_seq: int | None) -> dict:
    now = __import__("time").time()
    rows = [  # newest first, as the server answers
        {
            "seq": 3,
            "t": now - 5,
            "request_id": "req-bad",
            "model": "qwen3.8-27b",
            "status": 503,
            "path": "/v1/chat/completions",
            "prompt_tokens": 10,
            "cached_tokens": 0,
            "ttft_ms": None,
        },
        {
            "seq": 2,
            "t": now - 10,
            "request_id": "req-ok2",
            "model": "qwen3.8-27b",
            "status": 200,
            "path": "/v1/chat/completions",
            "prompt_tokens": 1000,
            "cached_tokens": 900,
            "ttft_ms": 300.0,
            "speculative": {"mode": "mtp", "acceptance_rate": 0.7},
        },
        {
            "seq": 1,
            "t": now - 20,
            "request_id": "req-ok1",
            "model": "qwen3.8-27b",
            "status": 200,
            "path": "/v1/chat/completions",
            "prompt_tokens": 1000,
            "cached_tokens": 0,
            "ttft_ms": 900.0,
        },
    ]
    if after_seq is not None:
        rows = [r for r in rows if r["seq"] > after_seq]
    return {"object": "list", "data": rows, "boot_id": "boot-a", "latest_seq": 3}


class Fake:
    """A gateway that answers the monitoring routes from canned data; ``deny`` paths answer 403."""

    def __init__(self) -> None:
        self.deny: set[str] = {"/debug/kv-cache", "/v1/yunshu/spec-decode"}
        self.fail_status = False
        self.hits: list[str] = []
        self.internal_headers: list[str | None] = []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # noqa: D102
                pass

            def do_GET(self):  # noqa: N802
                u = urlparse(self.path)
                fake.hits.append(self.path)
                fake.internal_headers.append(self.headers.get("X-Yunshu-Internal"))
                if u.path in fake.deny or (
                    fake.fail_status and u.path == "/v1/yunshu/status"
                ):
                    self._send(
                        403 if u.path in fake.deny else 500,
                        {"error": {"message": "nope"}},
                    )
                    return
                body = {
                    "/v1/yunshu/status": _status(),
                    "/v1/yunshu/memory": _memory(),
                    "/v1/yunshu/host": {"thermal": {"state": "nominal"}},
                    "/debug/spec-decode": {
                        "models": [{"model_id": "qwen3.8-27b", "draft_kind": "mtp"}],
                        "counters": [],
                    },
                    "/v1/yunshu/history": {
                        "series": {
                            "t": [1, 2, 3],
                            "completion_tokens_per_s": [10.0, 30.0, 50.0],
                        }
                    },
                    "/v1/yunshu/requests/recent": _recent(
                        int(parse_qs(u.query)["after_seq"][0])
                        if "after_seq" in parse_qs(u.query)
                        else None
                    ),
                }.get(u.path)
                self._send(200 if body is not None else 404, body or {})

            def _send(self, code: int, body: dict) -> None:
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        ThreadingHTTPServer.request_queue_size = (
            64  # the feed opens seven connections at once
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        ).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def fake():
    f = Fake()
    yield f
    f.close()


@pytest.fixture
def snap(fake):
    feed = top_data.Feed(top_data.Gateway(fake.url))
    try:
        yield feed.poll()
    finally:
        feed.close()


def test_feed_reads_every_source_and_remembers_refusals(fake):
    feed = top_data.Feed(top_data.Gateway(fake.url))
    try:
        s1 = feed.poll()
        assert s1.status and s1.memory and s1.debug_spec and s1.error is None
        assert s1.unavailable == {"kv": "HTTP 403", "spec": "HTTP 403"}
        assert s1.series == [
            10.0,
            30.0,
            50.0,
            52.4,
        ]  # history seed, then the live sample
        assert [r["request_id"] for r in s1.recent] == [
            "req-ok1",
            "req-ok2",
            "req-bad",
        ]  # oldest first
        fake.hits.clear()
        s2 = feed.poll()
        assert not any(
            h.startswith(
                ("/debug/kv-cache", "/v1/yunshu/spec-decode", "/v1/yunshu/history")
            )
            for h in fake.hits
        )
        assert any(
            "after_seq=3" in h for h in fake.hits
        )  # the cursor, not the whole ring again
        assert len(s2.recent) == 3 and len(s2.series) == 5
    finally:
        feed.close()


def test_feed_restart_resets_cursor_and_unreachable_is_an_error(fake):
    feed = top_data.Feed(top_data.Gateway(fake.url))
    try:
        feed.poll()
        feed._boot_id = "other-boot"
        feed.poll()
        assert [r["seq"] for r in feed._recent] == [
            1,
            2,
            3,
        ]  # restarted server: history dropped, not appended twice
        fake.fail_status = True
        s = feed.poll()
        assert (
            s.error and s.status is None and len(s.recent) == 3
        )  # stale rows stay for the banner
    finally:
        feed.close()
    dead = top_data.Feed(top_data.Gateway("http://127.0.0.1:9"), timeout=1.0)
    try:
        assert dead.poll().error
    finally:
        dead.close()


def test_derived_numbers(snap):
    rows = top_data.request_rows(snap.status)
    stages = {r["id"]: r["stage"] for r in rows}
    assert stages == {
        "req-decode-1": "decode",
        "req-prefill-2": "prefill 37%",
        "req-queued-3": "queued #1",
    }
    assert {r["id"]: r["tps"] for r in rows}[
        "req-prefill-2"
    ] is None  # tok/s is a decode number
    assert next(r for r in rows if r["id"] == "req-decode-1")["ttft_ms"] == 420.0
    assert [r["id"] for r in top_data.sort_rows(rows, "prompt", True)] == [
        "req-prefill-2",
        "req-decode-1",
        "req-queued-3",
    ]
    assert [r["id"] for r in top_data.sort_rows(rows, "tok/s", False)][
        0
    ] == "req-decode-1"  # missing sorts last either way
    assert [r["id"] for r in top_data.filter_rows(rows, "MESSAGES")] == [
        "req-prefill-2"
    ]
    p50, p95 = top_data.ttft_percentiles(snap.recent, snap.t)
    assert p50 == 600.0 and p95 == pytest.approx(870.0, abs=31)
    hit = top_data.apc_hit(snap)
    assert hit["lookup_rate"] is None and hit["token_rate"] == pytest.approx(900 / 2010)
    assert top_data.spec_summary(snap) == [
        {
            "mode": "mtp",
            "rounds": None,
            "per_round": None,
            "acceptance": 0.7,
            "source": "recent",
        }
    ]
    assert [e["request_id"] for e in top_data.errors(snap.recent)] == ["req-bad"]
    models = {m["id"]: m for m in top_data.model_rows(snap)}
    assert (
        models["qwen3.8-27b"]["drafter"] == "mtp"
        and models["qwen3.8-27b"]["weights_bytes"] == 16 * GIB
    )
    assert (
        models["qwen2.5-3b"]["state"] == "idle"
        and models["qwen3.8-27b"]["gpu_idle_fraction"] == 0.12
    )


def test_drafter_needs_measured_drafter_weights(snap):
    snap.memory["owners"] = [
        o for o in snap.memory["owners"] if o["kind"] != "drafter_weights"
    ]
    assert (
        top_data.model_rows(snap)[0]["drafter"] is None
    )  # draft_kind alone is the runner default, not a drafter


def test_model_weights_fall_back_to_size_gb(snap):
    snap.memory = None
    snap.status["models"][0].pop("size_bytes")
    snap.status["models"][0]["size_gb"] = (
        3.0  # single-model servers publish only size_gb
    )
    assert top_data.model_rows(snap)[0]["weights_bytes"] == 3 * GIB


def test_lifetime_spec_counters_and_apc_lookups_win_over_recent(snap):
    snap.spec = {
        "data": [
            {
                "mode": "dflash",
                "num_drafts": 100,
                "num_draft_tokens": 800,
                "num_accepted_tokens": 300,
            }
        ]
    }
    snap.kv = {"caches": [{"apc": {"lookups_hit": 75, "lookups_miss": 25}}]}
    sp = top_data.spec_summary(snap)[0]
    assert (sp["per_round"], sp["acceptance"], sp["source"]) == (3.0, 0.375, "lifetime")
    assert top_data.apc_hit(snap)["lookup_rate"] == 0.75


@pytest.mark.parametrize("width,height", [(80, 24), (100, 40), (120, 30), (80, 12)])
def test_frame_fits_the_terminal(snap, width, height):
    lines = render(snap, ViewState(), width, height)
    assert len(lines) == height
    assert all(len(ln.plain) <= width for ln in lines)


def test_frame_80x24_content(snap):
    text = frame_text(snap, ViewState(), 80, 24)
    for needle in (
        "yunshu top  v0.1.4  running  up 2h02m",
        "decode   52.4 tok/s",
        "TTFT p50/p95 600ms/900ms",
        "weights 16G",
        "live KV n/c",
        "admit 52 hold 1 refuse 0",
        "APC disk ssd 12G/200G",
        "spec mtp",
        "MODELS (2)",
        "qwen3.8-27b",
        "REQUESTS (3/3)",
        "sort: age (desc)",
        "prefill 37%",
        "queued #1",
        "ERRORS (1 of last 3",
        "req-bad",
        "q quit",
    ):
        assert needle in text, needle
    assert "pinned" not in text and "\x1b" not in text


def test_ascii_frame_has_no_non_ascii(snap):
    text = frame_text(snap, ViewState(ascii=True), 80, 24)
    assert text.isascii() and "[#" in text
    assert sparkline([1, 2, 4], 3, True).isascii() and sparkline(
        [1, 2, 4], 3, False
    ) != sparkline([1, 2, 4], 3, True)


def test_keys_sort_filter_select_pause_detail(snap):
    st = ViewState()
    render(snap, st, 80, 24)
    for k in ("s", "s"):  # age -> tok/s -> prompt
        st.handle_key(k)
    assert st.sort == "prompt"
    st.handle_key("r")
    assert st.reverse is False
    assert "sort: prompt (asc)" in frame_text(snap, st, 80, 24)
    st.handle_key("/")
    for ch in "queued":
        st.handle_key(ch)
    assert st.typing and "filter: queued_" in frame_text(snap, st, 80, 24)
    st.handle_key("enter")
    text = frame_text(snap, st, 80, 24)
    assert (
        "REQUESTS (1/3)" in text
        and "filter /queued/" in text
        and "req-decode-1" not in text
    )
    st.handle_key("j")
    assert st.selected == "req-queued-3" and "> req-que" in frame_text(snap, st, 80, 24)
    st.handle_key("enter")
    detail = frame_text(snap, st, 80, 24)
    assert (
        "REQUEST req-queued-3" in detail
        and "does not publish" in detail
        and "position 0" in detail
    )
    st.handle_key("esc")
    assert not st.detail
    st.handle_key("p")
    assert "[PAUSED]" in frame_text(snap, st, 80, 24)
    st.handle_key("/")
    st.handle_key("esc")
    assert st.filter == "" and not st.typing
    st.handle_key("?")
    assert "HELP" in frame_text(snap, st, 80, 24)
    st.handle_key("q")
    assert st.quit


def test_selection_follows_the_request_not_the_row(snap):
    st = ViewState()
    render(snap, st, 80, 24)
    st.handle_key("j")
    st.handle_key("j")
    chosen = st.selected
    st.handle_key("r")  # reordering keeps the same request selected
    render(snap, st, 80, 24)
    assert st.selected == chosen
    snap.status["requests"]["items"] = []  # it finished
    render(snap, st, 80, 24)
    assert st.selected is None


def test_many_requests_scroll_to_the_selection(snap):
    base = snap.status["requests"]["items"][0]
    snap.status["requests"]["items"] = [
        {**base, "request_id": f"r{i:03d}", "elapsed_s": float(i)} for i in range(60)
    ]
    st = ViewState(sort="age", reverse=False)
    render(snap, st, 80, 24)
    for _ in range(40):
        st.handle_key("j")
    text = frame_text(snap, st, 80, 24)
    assert "> r039" in text and len(text.splitlines()) == 24


def test_disconnected_banner_keeps_last_numbers(snap):
    snap.error = "boom"
    assert "DISCONNECTED boom" in frame_text(snap, ViewState(), 80, 24)
    empty = top_data.Snapshot(t=0.0, error="cannot connect")
    assert "waiting for the server" in frame_text(empty, ViewState(), 80, 24)


def test_no_memory_endpoint_says_so(snap):
    snap.memory = None
    snap.unavailable["memory"] = "HTTP 404"
    assert "Memory  n/a HTTP 404" in frame_text(snap, ViewState(), 80, 24)


def test_sparkline_scales_to_width():
    assert sparkline([], 5, False) == ""
    assert sparkline([0, 0], 4, False) == "  ▁▁"
    assert sparkline([1, 8], 2, False) == "▂█"
    assert len(sparkline(list(range(100)), 10, False)) == 10


def test_parse_keys():
    assert top_cmd.parse_keys(b"q") == ["q"]
    assert top_cmd.parse_keys(b"\x1b[A\x1b[B\r\x7f\x03") == [
        "up",
        "down",
        "enter",
        "backspace",
        "ctrl-c",
    ]
    assert top_cmd.parse_keys(b"\x1b") == ["esc"]
    assert top_cmd.parse_keys(b"\x1b[1;5C/x") == [
        "/",
        "x",
    ]  # an unknown escape sequence is dropped whole
    assert top_cmd.parse_keys("é".encode()) == ["é"]


def test_cli_once_prints_one_frame(fake):
    r = runner.invoke(app, ["top", "--once", "--url", fake.url])
    assert r.exit_code == 0, r.output
    assert "REQUESTS (3/3)" in r.stdout and all(
        len(ln) <= 80 for ln in r.stdout.splitlines()
    )


def test_cli_json_snapshot(fake):
    r = runner.invoke(app, ["--json", "top", "--url", fake.url])
    assert r.exit_code == 0, r.output
    out = json.loads(r.stdout)
    assert (
        out["object"] == "yunshu.top"
        and len(out["requests"]) == 3
        and out["errors"][0]["request_id"] == "req-bad"
    )
    assert (
        out["status"]["version"] == "0.1.4" and out["unavailable"]["kv"] == "HTTP 403"
    )
    assert "raw" not in out["requests"][0]


def test_cli_unreachable_exits_2_with_hint():
    r = runner.invoke(app, ["top", "--once", "--url", "http://127.0.0.1:9"])
    assert r.exit_code == 2 and "yunshu serve" in r.output
    r = runner.invoke(app, ["--json", "top", "--url", "http://127.0.0.1:9"])
    assert r.exit_code == 2 and "error" in json.loads(r.stdout)


def test_cli_rejects_unknown_sort(fake):
    r = runner.invoke(app, ["top", "--once", "--sort", "nope", "--url", fake.url])
    assert r.exit_code == 2


def test_feed_marks_monitoring_reads_internal(fake):
    feed = top_data.Feed(top_data.Gateway(fake.url))
    try:
        feed.poll()
        assert fake.internal_headers
        assert all(value == "1" for value in fake.internal_headers)
    finally:
        feed.close()
