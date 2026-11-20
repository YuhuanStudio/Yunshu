"""The WebSocket executor (``ws_case``) and the image and speech-roundtrip modes of ``modality`` against stand-in
servers: each passes on a correct server and fails on a broken one (a blank image, a seed that does not reach the
sampler, a silent WAV, a socket that closes early)."""

from __future__ import annotations

import io
import json
import math
import random
import struct
import sys
import time
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify.executors import Ctx, Fail, modality, ws_case  # noqa: E402
from yunshu_verify.spec import Cell  # noqa: E402

# ── ws_case ─────────────────────────────────────────────────────────────────────────────


# the name Starlette's TestClient raises; the executor matches it by name
class WebSocketDisconnect(Exception):  # noqa: N818
    def __init__(self, code: int = 1000):
        super().__init__(code)
        self.code = code


class FakeSession:
    """Frames the stand-in server sends, in order; ``None`` closes the socket, ``HANG`` sends nothing for a while."""

    HANG = object()

    def __init__(self, frames, sent):
        self.frames, self.sent = list(frames), sent

    def send_text(self, text):
        self.sent.append(text)

    def receive_text(self):
        if not self.frames:
            raise WebSocketDisconnect(1000)
        item = self.frames.pop(0)
        if item is FakeSession.HANG:
            time.sleep(1.5)
            raise WebSocketDisconnect(1000)
        if item is None:
            raise WebSocketDisconnect(1008)
        return item


class _CM:
    def __init__(self, client, path):
        self.client, self.path = client, path

    def __enter__(self):
        if self.client.refuse is not None:
            raise WebSocketDisconnect(self.client.refuse)
        self.client.paths.append(self.path)
        return self.client.session

    def __exit__(self, *exc):
        self.client.closed = True
        return False


class FakeWS:
    headers: dict = {}
    base_url = "http://127.0.0.1:18990/"

    def __init__(self, frames, refuse=None):
        self.sent: list[str] = []
        self.paths: list[str] = []
        self.closed = False
        self.refuse = refuse
        self.session = FakeSession(frames, self.sent)

    def websocket_connect(self, path, headers=None):
        return _CM(self, path)


def ws_cell(steps, **kw):
    return Cell(
        id="ws",
        covers=("route:WS /x",),
        level="L1",
        kind="ws_case",
        params={"step": steps, **kw},
    )


def ws_ctx(frames, refuse=None, **vars_):
    client = FakeWS(frames, refuse)
    return Ctx(client=client, vars={"model": "m", **vars_}), client


def js(**kw):
    return json.dumps(kw)


CONNECT = {
    "connect": "/v1/realtime?model=${model}",
    "expect": [{"json": "accepted", "eq": True}],
}
SESSION = {
    "recv": {"until": ["session.created"]},
    "within": 5,
    "expect": [{"json": "last_type", "eq": "session.created"}],
}


def test_ws_happy_path_passes_and_closes():
    frames = [
        js(type="session.created", session={"type": "realtime"}),
        js(type="session.updated"),
    ]
    steps = [
        CONNECT,
        SESSION,
        {"send": {"type": "session.update"}, "expect": [{"json": "sent", "eq": True}]},
        {
            "recv": {"until": "session.updated"},
            "within": 5,
            "expect": [{"json": "last_type", "eq": "session.updated"}],
        },
        {"close": True, "expect": [{"json": "closed", "eq": True}]},
    ]
    ws_case.validate(ws_cell(steps))
    ctx, client = ws_ctx(frames)
    out = ws_case.run(ws_cell(steps), ctx)
    assert out.evidence["accepted"] is True
    assert client.paths == ["/v1/realtime?model=m"]
    assert client.closed
    assert json.loads(client.sent[0]) == {"type": "session.update"}


def test_ws_early_close_fails_before_the_awaited_event():
    # the server sends one event and closes: the response never completes
    frames = [js(type="session.created"), js(type="response.created"), None]
    steps = [
        CONNECT,
        SESSION,
        {
            "recv": {"until": ["response.done"]},
            "within": 5,
            "expect": [{"json": "last_type", "eq": "response.done"}],
        },
    ]
    ctx, client = ws_ctx(frames)
    with pytest.raises(Fail, match="closed the websocket.*before"):
        ws_case.run(ws_cell(steps), ctx)
    assert client.closed  # the socket is closed even when a step fails


def test_ws_refused_handshake_is_judged_by_the_cell():
    steps = [{"connect": "/v1/realtime", "expect": [{"json": "accepted", "eq": False}]}]
    ctx, _ = ws_ctx([], refuse=1008)
    out = ws_case.run(ws_cell(steps), ctx)
    assert out.evidence["accepted"] is False
    # the same refusal fails a cell that expects the socket to open
    ctx, _ = ws_ctx([], refuse=1008)
    with pytest.raises(Fail, match="accepted"):
        ws_case.run(ws_cell([CONNECT]), ctx)


def test_ws_unreachable_server_is_not_a_verdict():
    class Down(FakeWS):
        def websocket_connect(self, path, headers=None):
            raise ConnectionRefusedError("nothing listens")

    ctx = Ctx(client=Down([]), vars={"model": "m"})
    with pytest.raises(
        ConnectionRefusedError
    ):  # INFRA in the runner, never a FAIL and never a pass
        ws_case.run(ws_cell([CONNECT]), ctx)


def test_ws_silence_is_a_failure_at_the_deadline():
    frames = [js(type="session.created"), FakeSession.HANG]
    steps = [
        CONNECT,
        SESSION,
        {
            "recv": {"until": ["response.done"]},
            "within": 0.2,
            "expect": [{"json": "last_type", "eq": "response.done"}],
        },
    ]
    ctx, _ = ws_ctx(frames)
    with pytest.raises(Fail, match="no \\['response.done'\\] within 0.2s"):
        ws_case.run(ws_cell(steps), ctx)


def test_ws_wrong_event_order_fails_the_expectation():
    frames = [js(type="session.created"), js(type="error", error={"message": "bad"})]
    steps = [
        CONNECT,
        SESSION,
        {
            "recv": {"count": 1},
            "within": 5,
            "expect": [{"json": "last_type", "eq": "session.updated"}],
        },
    ]
    ctx, _ = ws_ctx(frames)
    with pytest.raises(Fail, match="last_type"):
        ws_case.run(ws_cell(steps), ctx)


def test_ws_saved_value_feeds_the_next_frame():
    frames = [
        js(type="response.completed", response={"id": "resp_9"}),
        js(type="response.completed", response={}),
    ]
    steps = [
        {"connect": "/v1/responses", "expect": [{"json": "accepted", "eq": True}]},
        {
            "recv": {"until": ["response.completed"]},
            "within": 5,
            "save": {"rid": "last.response.id"},
            "expect": [{"json": "last_type", "eq": "response.completed"}],
        },
        {
            "send": {"type": "response.create", "previous_response_id": "${rid}"},
            "expect": [{"json": "sent", "eq": True}],
        },
    ]
    ctx, client = ws_ctx(frames)
    ws_case.run(ws_cell(steps), ctx)
    assert json.loads(client.sent[0])["previous_response_id"] == "resp_9"


def test_ws_send_after_refused_connect_fails():
    steps = [
        {"connect": "/v1/realtime", "expect": [{"json": "accepted", "eq": False}]},
        {"send": {"type": "x"}, "expect": [{"json": "sent", "eq": True}]},
    ]
    ctx, _ = ws_ctx([], refuse=1008)
    with pytest.raises(Fail, match="no open socket"):
        ws_case.run(ws_cell(steps), ctx)


def test_ws_validate_rejects_malformed_cells():
    ok = [CONNECT, SESSION]
    ws_case.validate(ws_cell(ok))
    bad_cases = [
        [
            {"send": {"type": "x"}, "expect": [{"json": "sent", "eq": True}]}
        ],  # first step is not a connect
        [
            CONNECT,
            {
                "recv": {"until": ["a"], "count": 1},
                "expect": [{"json": "sent", "eq": True}],
            },
        ],  # two recv modes
        [CONNECT, {"recv": {"until": ["a"]}, "expect": []}],  # no expectation
        [
            CONNECT,
            {
                "send": {"type": "x"},
                "close": True,
                "expect": [{"json": "sent", "eq": True}],
            },
        ],  # two actions
        [
            CONNECT,
            {"send_raw": {"type": "x"}, "expect": [{"json": "sent", "eq": True}]},
        ],  # raw takes a string
        [
            CONNECT,
            {"connect": "no-slash", "expect": [{"json": "accepted", "eq": True}]},
        ],
    ]
    for steps in bad_cases:
        with pytest.raises(ValueError):
            ws_case.validate(ws_cell(steps))


def test_ws_url_follows_the_served_scheme():
    assert (
        ws_case._ws_url("http://127.0.0.1:18990/", "/v1/realtime?model=m")
        == "ws://127.0.0.1:18990/v1/realtime?model=m"
    )
    assert (
        ws_case._ws_url("https://h.example", "/v1/stream")
        == "wss://h.example/v1/stream"
    )


# ── modality: image ─────────────────────────────────────────────────────────────────────


class Resp:
    def __init__(self, status=200, body=None, content=b""):
        self.status_code, self._body, self.content = status, body, content
        self.text = str(body)

    def json(self):
        return self._body


class HTTP:
    """Routes by path; a route is ``fn(kw) -> Resp``. Unknown GETs (the model card) are 404, so no voice is chosen."""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def post(self, path, **kw):
        self.calls.append((path, kw))
        return self.routes[path](kw)

    def get(self, path, **kw):
        return Resp(404, {})


def ictx(routes):
    return Ctx(client=HTTP(routes), vars={"model": "z"})


def img_cell(**kw):
    return Cell(
        id="img",
        covers=("x",),
        level="L1",
        kind="modality",
        params={"mode": "image", "size": "64x64", "steps": 2, **kw},
    )


def png_bytes(im) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def generated(prompt: str, seed: int, *, size=64) -> bytes:
    """A stand-in model: its pixels depend on the prompt's colour word and the seed (noise, not blank)."""
    from PIL import Image

    rnd = random.Random(seed)
    im = Image.new("RGB", (size, size))
    tint = (
        (200, 40, 40)
        if "red" in prompt
        else (40, 200, 40)
        if "green" in prompt
        else (120, 120, 120)
    )
    im.putdata(
        [
            tuple(min(255, max(0, c + rnd.randrange(-60, 61))) for c in tint)
            for _ in range(size * size)
        ]
    )
    return png_bytes(im)


def image_route(render, *, bogus_status=400):
    def route(kw):
        j = kw["json"]
        if j.get("response_format") == "bogus":
            return Resp(bogus_status, {"error": "bad format"})
        import base64

        png = render(j["prompt"], j["seed"])
        return Resp(200, {"data": [{"b64_json": base64.b64encode(png).decode()}]})

    return route


def test_image_passes_on_a_seeded_non_blank_png():
    ctx = ictx({"/v1/images/generations": image_route(lambda p, s: generated(p, s))})
    out = modality.run(img_cell(), ctx)
    assert out.evidence["size"] == "64x64" and out.evidence["variance"] > 100


def test_image_contrast_passes_when_the_prompt_steers_colour():
    ctx = ictx({"/v1/images/generations": image_route(lambda p, s: generated(p, s))})
    out = modality.run(img_cell(contrast=True), ctx)
    assert out.evidence["rgb_red_prompt"][0] > out.evidence["rgb_red_prompt"][1]


def test_image_blank_fails():
    def blank(prompt, seed):
        from PIL import Image

        return png_bytes(Image.new("RGB", (64, 64), (128, 128, 128)))

    with pytest.raises(Fail, match="blank or flat"):
        modality.run(img_cell(), ictx({"/v1/images/generations": image_route(blank)}))


def test_image_same_seed_different_pixels_fails():
    # randomness that ignores the seed: two requests with seed 7 disagree
    with pytest.raises(Fail, match="same seed gave different pixels"):
        modality.run(
            img_cell(),
            ictx(
                {
                    "/v1/images/generations": image_route(
                        lambda p, s: generated(p, random.random())
                    )
                }
            ),
        )


def test_image_seed_that_never_reaches_the_sampler_fails():
    # the output ignores the seed entirely: another seed gives the same pixels
    with pytest.raises(Fail, match="another seed gave the same pixels"):
        modality.run(
            img_cell(),
            ictx({"/v1/images/generations": image_route(lambda p, s: generated(p, 0))}),
        )


def test_image_bogus_response_format_must_be_refused():
    with pytest.raises(Fail, match="must be a 4xx"):
        modality.run(
            img_cell(),
            ictx(
                {
                    "/v1/images/generations": image_route(
                        lambda p, s: generated(p, s), bogus_status=200
                    )
                }
            ),
        )


def test_image_contrast_fails_when_the_prompt_is_ignored():
    with pytest.raises(Fail, match="not redder"):
        modality.run(
            img_cell(contrast=True),
            ictx(
                {
                    "/v1/images/generations": image_route(
                        lambda p, s: generated("plain", s)
                    )
                }
            ),
        )


def test_image_wrong_size_and_non_png_fail():
    def jpeg(prompt, seed):
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (1, 2, 3)).save(buf, "JPEG")
        return buf.getvalue()

    with pytest.raises(Fail, match="not PNG"):
        modality.run(img_cell(), ictx({"/v1/images/generations": image_route(jpeg)}))
    with pytest.raises(Fail, match="asked for 64x64"):
        modality.run(
            img_cell(),
            ictx(
                {
                    "/v1/images/generations": image_route(
                        lambda p, s: generated(p, s, size=32)
                    )
                }
            ),
        )


def test_image_size_and_steps_are_validated():
    with pytest.raises(ValueError):
        modality.validate(img_cell(size="64"))
    with pytest.raises(ValueError):
        modality.validate(img_cell(size="32x32"))


# ── modality: speech round trip and VoiceDesign ─────────────────────────────────────────


def wav(seconds: float, freq: float | None, amp: int = 8000) -> bytes:
    n = int(seconds * 16000)
    frames = b"".join(
        struct.pack(
            "<h",
            0 if freq is None else int(amp * math.sin(2 * math.pi * freq * i / 16000)),
        )
        for i in range(n)
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(frames)
    return buf.getvalue()


class Speech:
    """A stand-in TTS and ASR pair: the transcript of each WAV it made is the text it was made from."""

    def __init__(self, silent=False):
        self.book: dict[bytes, str] = {}
        self.silent = silent

    def speech(self, kw):
        text = kw["json"]["input"]
        # a broken synthesiser: no sound, so the transcriber has nothing to hear
        if self.silent:
            return Resp(200, None, wav(0.8, None))
        # the duration and the pitch depend on the text, so each phrase has its own audio
        audio = wav(0.4 + len(text) / 120, 200 + (sum(map(ord, text)) % 300))
        self.book[audio] = text
        return Resp(200, None, audio)

    def transcribe(self, kw):
        audio = kw["files"]["file"][1]
        return Resp(200, {"text": self.book.get(audio, "")})


def roundtrip_cell(**kw):
    return Cell(
        id="rt",
        covers=("x",),
        level="L1",
        kind="modality",
        params={"mode": "roundtrip", **kw},
    )


def test_tts_asr_roundtrip_passes_when_the_words_come_back():
    s = Speech()
    out = modality.run(
        roundtrip_cell(),
        ictx({"/v1/audio/speech": s.speech, "/v1/audio/transcriptions": s.transcribe}),
    )
    assert (
        all(o >= 0.8 for o in out.evidence["overlaps"])
        and len(out.evidence["overlaps"]) == 2
    )


def test_silent_wav_fails_the_roundtrip():
    s = Speech(silent=True)
    with pytest.raises(Fail, match="of the words came back"):
        modality.run(
            roundtrip_cell(),
            ictx(
                {"/v1/audio/speech": s.speech, "/v1/audio/transcriptions": s.transcribe}
            ),
        )


def test_roundtrip_loads_both_models_and_stops_on_refusal():
    s = Speech()
    ctx = ictx(
        {
            "/v1/models/load": lambda kw: Resp(500, {"error": "no"}),
            "/v1/audio/speech": s.speech,
            "/v1/audio/transcriptions": s.transcribe,
        }
    )
    with pytest.raises(
        Fail, match="/v1/models/load"
    ):  # the speaker is loaded before the transcriber; either refusal stops the cell
        modality.run(roundtrip_cell(asr_model="qwen3-asr"), ctx)
    ok = ictx(
        {
            "/v1/models/load": lambda kw: Resp(200, {"id": kw["json"]["model"]}),
            "/v1/audio/speech": s.speech,
            "/v1/audio/transcriptions": s.transcribe,
        }
    )
    modality.run(roundtrip_cell(asr_model="qwen3-asr"), ok)
    transcribed = [
        kw for path, kw in ok.client.calls if path == "/v1/audio/transcriptions"
    ]
    assert transcribed and transcribed[0]["data"]["model"] == "qwen3-asr"


def voice_routes(instruct_freq):
    """Each voice description makes its own tone; ``instruct_freq`` maps the description to a pitch."""

    def speech(kw):
        return Resp(200, None, wav(0.9, instruct_freq(kw["json"].get("instruct"))))

    return {"/v1/audio/speech": speech}


PAIR = [
    "a deep, slow, calm male voice",
    "a bright, energetic, high-pitched young female voice",
]


def test_voice_design_pair_passes_when_the_descriptions_differ():
    routes = voice_routes(lambda d: 110 if d == PAIR[0] else 660)
    out = modality.run(roundtrip_cell(check="voice_pair", instructs=PAIR), ictx(routes))
    assert out.evidence["mean_abs_diff"] > 50


def test_voice_design_fails_when_the_description_is_ignored():
    routes = voice_routes(lambda d: 220)  # the same audio whatever the description says
    with pytest.raises(Fail, match="same audio"):
        modality.run(roundtrip_cell(check="voice_pair", instructs=PAIR), ictx(routes))


def test_voice_design_fails_on_silence():
    routes = {"/v1/audio/speech": lambda kw: Resp(200, None, wav(0.9, None))}
    with pytest.raises(Fail, match="silence"):
        modality.run(roundtrip_cell(check="voice_pair", instructs=PAIR), ictx(routes))


def test_voice_pair_needs_two_descriptions():
    with pytest.raises(ValueError):
        modality.validate(roundtrip_cell(check="voice_pair", instructs=[PAIR[0]]))
    with pytest.raises(ValueError):
        modality.validate(roundtrip_cell(check="other"))


def test_voice_design_fails_on_silence_even_when_the_lengths_differ():
    # two silent clips of different lengths differ in length, but neither is a voice
    routes = {
        "/v1/audio/speech": lambda kw: Resp(
            200, None, wav(0.9 if kw["json"].get("instruct") == PAIR[0] else 0.5, None)
        )
    }
    with pytest.raises(Fail, match="silence"):
        modality.run(roundtrip_cell(check="voice_pair", instructs=PAIR), ictx(routes))


def test_image_contrast_fails_when_one_prompt_gives_a_flat_image():
    def route(kw):
        import base64

        from PIL import Image

        j = kw["json"]
        if j.get("response_format") == "bogus":
            return Resp(400, {"error": "bad format"})
        if "red" in j["prompt"]:  # the red prompt's image is flat grey
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (128, 128, 128)).save(buf, "PNG")
            png = buf.getvalue()
        else:
            png = generated(j["prompt"], j["seed"])
        return Resp(200, {"data": [{"b64_json": base64.b64encode(png).decode()}]})

    with pytest.raises(Fail, match="red prompt's image is blank or flat"):
        modality.run(
            img_cell(contrast=True, prompt="a plain table"),
            ictx({"/v1/images/generations": route}),
        )
