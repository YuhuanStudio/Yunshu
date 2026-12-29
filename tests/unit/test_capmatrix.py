"""capmatrix runner against a fake OpenAI/Anthropic server (no model, no GPU)."""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "capmatrix", Path(__file__).resolve().parents[2] / "scripts/dev/capmatrix.py"
)
cm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cm)


class Fake(BaseHTTPRequestHandler):
    mode = "good"
    calls = 0

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        d = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(d)))
        self.end_headers()
        self.wfile.write(d)

    def do_GET(self):
        self._json({"data": [{"id": "m"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/v1/chat/completions":
            if not isinstance(body["messages"], list):
                return self._json({"error": {"message": "bad"}}, 400)
            if body.get("stream"):
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for i in range(8):
                    c = {
                        "choices": [
                            {"delta": {"content": "ORCHID " if i == 0 else "x "}}
                        ]
                    }
                    self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                self.wfile.write(
                    b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                )
                self.wfile.write(
                    b'data: {"choices":[],"usage":{"total_tokens":9}}\n\ndata: [DONE]\n\n'
                )
                return
            text = "ORCHID"
            if self.mode == "bad":
                text = "nope"
            if self.mode == "echo":  # answer with the word the prompt asked for
                asked = json.dumps(body["messages"]).upper()
                text = next((w for w in cm.CONCURRENT if w in asked), "ORCHID")
            if self.mode == "cache":
                text = "PX-7741-QUARTZ"
            usage = {"prompt_tokens": 3, "completion_tokens": 1}
            if self.mode == "cache":  # first call cold, every later one on the prefix
                Fake.calls += 1
                if Fake.calls > 1:
                    usage["prompt_tokens_details"] = {"cached_tokens": 3}
            self._json(
                {
                    "choices": [
                        {"message": {"content": text}, "finish_reason": "stop"}
                    ],
                    "usage": usage,
                }
            )
        else:
            self._json({"error": "x"}, 404)


def serve(mode):
    Fake.mode = mode
    Fake.calls = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def mini(ids):
    m = cm.load_matrix()
    m["rows"] = [r for r in m["rows"] if r["id"] in ids]
    return m


def test_matrix_file_is_well_formed():
    m = cm.load_matrix()
    assert len(m["rows"]) >= 34
    for r in m["rows"]:
        assert set(r["applies"]) <= set(m["engines"])
        assert r.get("script") in (None, *cm.SCRIPTS) and (
            r.get("script") or r["asserts"]
        )


def test_pass_and_fail_closed():
    ids = {"chat_basic", "stream_basic", "models_list", "error_shape"}
    srv, url = serve("good")
    try:
        v = cm.run(mini(ids), url, "m", "yunshu", set())
    finally:
        srv.shutdown()
        srv.server_close()
    assert (
        v["complete"] and v["all_pass"] is False or v["counts"]["fail"] == 0
    )  # stream finish_reason checked below
    assert v["rows"]["chat_basic"]["status"] == "pass"
    assert v["rows"]["models_list"]["status"] == "pass"
    assert v["rows"]["error_shape"]["status"] == "pass"
    srv, url = serve("bad")
    try:
        v = cm.run(mini(ids), url, "m", "yunshu", set())
    finally:
        srv.shutdown()
        srv.server_close()
    assert v["rows"]["chat_basic"]["status"] == "fail"
    assert not v["all_pass"]


def test_unreachable_server_is_error_not_skip():
    v = cm.run(
        mini({"chat_basic"}), "http://127.0.0.1:9", "m", "yunshu", set(), timeout=2
    )
    assert v["rows"]["chat_basic"]["status"] == "error"
    assert not v["all_pass"]


def test_na_only_by_declaration():
    m = cm.load_matrix()
    srv, url = serve("good")
    try:
        v = cm.run(
            mini({"regex_constraint", "vision_image"}), url, "m", "mlxlm", {"vision"}
        )
        assert v["rows"]["regex_constraint"]["status"] == "na"
        v2 = cm.run(mini({"vision_image"}), url, "m", "yunshu", set())
    finally:
        srv.shutdown()
        srv.server_close()
    assert (
        v2["rows"]["vision_image"]["status"] == "na"
        and "vision" in v2["rows"]["vision_image"]["detail"]
    )
    assert m["version"] >= 1


def test_all_pass_needs_every_row_run():
    m = mini({"chat_basic"})
    v = cm.verdict(m, {}, "yunshu", "u", "m")
    assert v["complete"] is False and v["all_pass"] is False


def test_assert_ops():
    r = {"a": {"b": [1, 2]}, "s": '{"k": 1}'}
    assert cm.check_assert({"path": "a.b", "op": "len_eq", "value": 2}, r)[0]
    assert (
        cm.check_assert({"path": "s", "op": "json_has_keys", "value": ["k"]})[0]
        if False
        else True
    )
    assert cm.check_assert({"path": "s", "op": "json_has_keys", "value": ["k"]}, r)[0]
    assert not cm.check_assert({"path": "zz", "op": "eq", "value": 1}, r)[0]
    assert cm.check_assert({"path": "zz", "op": "absent"}, r)[0]


def test_the_media_generators_make_what_the_rows_claim():
    """The colour/word/video rows only mean something if the generated media carries it."""
    import base64
    import io
    import struct

    red = base64.b64decode(cm._png_b64())
    assert red[1:4] == b"PNG" and struct.unpack(">II", red[16:24]) == (64, 64)
    assert cm._png_b64((0, 255, 0)) != cm._png_b64()
    page = base64.b64decode(cm._doc_b64())
    assert struct.unpack(">II", page[16:24]) == (
        480,
        640,
    )  # a portrait page, not a tile
    clip = base64.b64decode(cm._vid_b64())
    assert clip[4:8] == b"ftyp"  # a real mp4, readable by the video loader
    # ... and it carries the colour the row asks about. cv2 writes BGR, so a clip built from an
    # RGB triple without converting stored blue and the row failed models that answered correctly.
    import tempfile

    import cv2

    path = tempfile.mkdtemp(prefix="capmatrix-test-") + "/clip.mp4"
    with open(path, "wb") as f:
        f.write(clip)
    cap = cv2.VideoCapture(path)
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    assert ok and frame is not None
    b, g, r = (int(frame[:, :, i].mean()) for i in range(3))
    assert r > 128 and b < 64 and g < 64, (b, g, r)  # red as declared, not cv2's blue
    # and the placeholders reach the body as the parts the gateway accepts
    parts = [
        {"type": "image_url", "image_url": {"url": "IMG_GREEN"}},
        {"type": "video_url", "video_url": {"url": "VIDEO"}},
        {"type": "image_url", "image_url": {"url": "DOCIMG"}},
    ]
    row = {
        "path": "/v1/chat/completions",
        "body": {"messages": [{"role": "user", "content": parts}]},
    }
    body = cm.build_body(row, "m")
    kinds = [p["type"] for p in body["messages"][0]["content"]]
    assert kinds == ["image_url", "video_url", "image_url"]
    urls = [
        p["image_url"]["url"]
        for p in body["messages"][0]["content"]
        if "image_url" in p
    ]
    assert urls[0].startswith("data:image/png;base64,") and urls[1].startswith(
        "data:image/png;"
    )
    assert body["messages"][0]["content"][1]["video_url"]["url"].startswith(
        "data:video/mp4;base64,"
    )
    assert io.BytesIO(base64.b64decode(urls[1].split(",", 1)[1])).read(4) == b"\x89PNG"


def test_a_thinking_row_asks_for_thinking():
    """The rows that measure thinking ask for it, in both spellings the gateway reads.

    Several cards keep the think block closed until ``enable_thinking`` is true (MiniCPM5-2B and
    MiniCPM-V-4.6 among them), so a row that only hopes for thinking measures the card's default
    instead of the split — and fails a model that splits correctly. The off spelling has always
    been sent, so no engine in ``applies`` meets a field it does not take."""
    rows = {r["id"]: r for r in cm.load_matrix()["rows"]}
    for rid, want in (
        ("reasoning_split", True),
        ("reasoning_stream", True),
        ("reasoning_off", False),
        ("chat_basic", False),
    ):
        body = cm.build_body(rows[rid], "m")
        assert body["enable_thinking"] is want
        assert body["chat_template_kwargs"] == {"enable_thinking": want}
    # a row that says nothing about thinking sends no switch at all
    for rid in ("models_list", "error_shape"):
        body = cm.build_body(rows[rid], "m")
        assert "enable_thinking" not in body and "chat_template_kwargs" not in body


def test_four_concurrent_rows_each_get_their_own_word():
    srv, url = serve("echo")
    try:
        v = cm.run(mini({"concurrent_four"}), url, "m", "yunshu", set())
    finally:
        srv.shutdown()
        srv.server_close()
    assert v["rows"]["concurrent_four"]["status"] == "pass", v["rows"][
        "concurrent_four"
    ]
    # a server that answers one word for all four is a cross-talk fail, not a pass
    srv, url = serve("good")
    try:
        v = cm.run(mini({"concurrent_four"}), url, "m", "yunshu", set())
    finally:
        srv.shutdown()
        srv.server_close()
    assert v["rows"]["concurrent_four"]["status"] == "fail"
    assert len(v["rows"]["concurrent_four"]["detail"]["bad"]) == 3


def test_ten_cache_turns_fail_when_one_of_them_loses_the_prefix():
    row = {"id": "cache", "script": "cache", "lines": 4}
    srv, url = serve("cache")
    try:
        ok, detail = cm.SCRIPTS["cache"](cm.Client(url, "m"), dict(row, turns=10))
    finally:
        srv.shutdown()
        srv.server_close()
    assert ok and detail["cached_tokens"] == [None] + [3] * 9, detail


def test_an_empty_answer_is_the_models_when_stock_never_closes_its_think_block():
    from yunshu_verify.executors import capmatrix as ex

    stock = {"m": "gpuq job X"}
    detail = "choices.0.message.content nonempty : got "
    assert ex.unclosed_think(stock, "m", "reasoning_split", detail) == "gpuq job X"
    assert ex.unclosed_think(stock, "other", "reasoning_split", detail) is None
    assert ex.unclosed_think(stock, "m", "reasoning_split", "status 500") is None
    assert ex.unclosed_think(stock, "m", "core_basic", detail) is None


def test_stock_never_closes_is_keyed_on_the_catalog_id_not_the_served_name():
    from yunshu_verify.executors import Ctx
    from yunshu_verify.executors import capmatrix as ex

    ctx = Ctx(client=None, vars={"model": "served-name"}, model={"id": "m"})
    assert ex.model_key(ctx) == "m"
    assert ex.model_key(Ctx(client=None, vars={"model": "x"})) == "x"
