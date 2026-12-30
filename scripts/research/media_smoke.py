"""One real-server pass over the media changes of fix/media-r2 (H84), under gpuq.

    python scripts/research/media_smoke.py <omni> <small vision> <image> <kokoro> <qwen3-asr> <voxtral> <port>

``serve --models-dir`` over the checkpoints: speech as mp3 with a voice option refused and a hinted transcription
(all loaded on demand), an image edit that loads its model, two spoken turns, unload and see the memory come back (and the
next request refused, not served by the old model); live transcription (Voxtral gives words while the speech goes on, Qwen3-ASR several deltas); one Realtime turn with a picture; one picture cancelled by a
client that leaves. The server is killed on every exit path. Exits nonzero when a step fails.
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import base64
import http.client
import io
import json
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

GIB = 2**30


def check_port(port: int) -> int:
    if not 18990 <= port <= 18999:
        raise SystemExit(f"port {port} outside 18990-18999")
    return port


def red_png() -> str:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (224, 224), (220, 20, 20)).save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


class Server:
    def __init__(self, port: int):
        self.base = f"http://127.0.0.1:{port}"
        self.port = port

    def call(self, path: str, body: dict | None = None, timeout: float = 600):
        req = urllib.request.Request(
            self.base + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def upload(self, path: str, fields: dict, name: str, data: bytes):
        boundary = "yunshu-smoke"
        body = b"".join(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
            for k, v in fields.items()
        )
        body += (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n"
            ).encode()
            + data
            + f"\r\n--{boundary}--\r\n".encode()
        )
        req = urllib.request.Request(
            self.base + path,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def active_gib(self) -> float:
        code, raw = self.call("/debug/system")
        if code != 200:
            raise RuntimeError(f"/debug/system {code} {raw[:200]!r}")
        return json.loads(raw)["gpu"]["active_bytes"] / GIB


def speak(server: Server, history: list | None = None) -> tuple[int, str, str]:
    code, raw = server.call(
        "/v1/omni/speech/stream",
        {
            "text": "Say hello in one short sentence."
            if history is None
            else "Say it once more.",
            "thinker_max_new_tokens": 24,
            **({"history": history} if history else {}),
        },
    )
    events = [
        json.loads(line[6:])
        for line in raw.decode().splitlines()
        if line.startswith("data: {")
    ]
    audio = sum(len(e["delta"]) for e in events if e.get("type") == "audio")
    text = "".join(e.get("delta", "") for e in events if e.get("type") == "text")
    errors = "; ".join(e.get("message", "") for e in events if e.get("type") == "error")
    return (code, text, errors) if not audio else (code, f"{audio} {text}", errors)


def realtime_picture(port: int, model: str) -> str:
    from websockets.sync.client import connect

    url = f"ws://127.0.0.1:{port}/v1/realtime?model={model}"
    text = ""
    with connect(url, max_size=None, open_timeout=600) as ws:
        ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"modalities": ["text"], "turn_detection": None},
                }
            )
        )
        ws.send(
            json.dumps(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_image", "image_url": red_png()},
                            {
                                "type": "input_text",
                                "text": "What colour is this picture? One word.",
                            },
                        ],
                    },
                }
            )
        )
        ws.send(json.dumps({"type": "response.create"}))
        end = time.time() + 600
        while time.time() < end:
            event = json.loads(ws.recv(timeout=600))
            kind = event.get("type", "")
            if kind.endswith((".delta",)) and "text" in kind:
                text += event.get("delta", "")
            if kind == "error":
                raise RuntimeError(f"realtime error: {event.get('error')}")
            if kind == "response.done":
                return text
    raise RuntimeError("no response.done")


def leave_a_picture(port: int, model: str, after_s: float) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=after_s)
    conn.request(
        "POST",
        "/v1/images/generations",
        body=json.dumps(
            {"model": model, "prompt": "cancelme a lake", "num_inference_steps": 40}
        ),
        headers={"Content-Type": "application/json"},
    )
    try:
        conn.getresponse()
        raise RuntimeError(
            "the picture finished before the client left: nothing tested"
        )
    except TimeoutError:
        pass
    finally:
        conn.close()


def main(argv: list[str]) -> int:
    if len(argv) != 7:
        print(__doc__)
        return 2
    dirs = [Path(a) for a in argv[:6]]
    port = check_port(int(argv[6]))
    omni, vision, image, tts, asr, voxtral = (d.name for d in dirs)
    failed: list[str] = []

    def step(name: str, ok: bool, detail: str) -> None:
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
        if not ok:
            failed.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp, "models")
        models.mkdir()
        for d in dirs:
            (models / d.name).symlink_to(d)
        log = Path(tmp, "server.log")
        with log.open("wb") as out:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "yunshu_cli",
                    "serve",
                    "--models-dir",
                    str(models),
                    "--host",
                    "127.0.0.1",
                    "-p",
                    str(port),
                ],
                env=_hermetic.server_env(
                    declared=dict(
                        _hermetic.scrub()[0],
                        YUNSHU_AUTH_DISABLED="1",
                        YUNSHU_DEBUG_ROUTES="1",
                        HOME=tmp,
                    )
                ),
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        server = Server(port)
        try:
            end = time.time() + 240
            while True:
                if proc.poll() is not None or time.time() > end:
                    raise RuntimeError("server did not come up")
                try:
                    if server.call("/health", timeout=3)[0] == 200:
                        break
                except OSError:
                    time.sleep(2)
            # none of these is loaded: each route loads its model
            code, raw = server.call(
                "/v1/audio/speech",
                {"model": tts, "input": "Hello from Yunshu.", "voice": "marin"},
            )
            mp3 = code == 200 and (raw[:3] == b"ID3" or raw[:1] == b"\xff")
            step(
                "speech is mp3 by default", mp3, f"{code} {len(raw)} bytes {raw[:4]!r}"
            )
            code2, listed = server.call("/v1/audio/voices")
            step(
                "voice packs are listed",
                b"af_alloy" in listed,
                f"{code2} {listed[:100]!r}",
            )
            code2, why = server.call(
                "/v1/audio/speech", {"model": tts, "input": "Hi.", "top_k": 5}
            )
            step(
                "an option Kokoro lacks",
                code2 == 400 and b"top_k" in why,
                f"{code2} {why[:120]!r}",
            )
            code2, heard = server.upload(
                "/v1/audio/transcriptions",
                {"model": asr, "prompt": "Yunshu"},
                "hello.mp3",
                raw,
            )
            step(
                "hinted transcription",
                code2 == 200 and b"ello" in heard,
                f"{code2} {heard[:120]!r}",
            )
            from live_transcript_probe import TEXT, transcribe_live

            code2, pcm = server.call(
                "/v1/audio/speech",
                {
                    "model": tts,
                    "input": TEXT,
                    "voice": "marin",
                    "response_format": "pcm",
                },
            )
            # voxtral is not loaded: the session loads it while the speech arrives
            for name in (voxtral, asr):
                got = transcribe_live(port, name, pcm)
                live = got["before_end"] > 0 if name == voxtral else got["deltas"] > 1
                step(
                    f"live transcription {name}",
                    live and "fox" in got["transcript"].lower(),
                    json.dumps({k: v for k, v in got.items() if k != "window"}),
                )
            server.call(f"/v1/models/unload/{voxtral}", {})
            code2, raw = server.call(
                "/v1/images/edits",
                {
                    "model": image,
                    "prompt": "a blue square",
                    "image": red_png().split(",", 1)[1],
                    "num_inference_steps": 2,
                    "size": "512x512",
                },
            )
            step("an edit loads its model", code2 == 200, f"{code2} {raw[:80]!r}")
            for name in (tts, asr, image):
                server.call(f"/v1/models/unload/{name}", {})
            time.sleep(3)
            base = server.active_gib()
            code, raw = server.call("/v1/models/load", {"model": omni})
            step("load omni", code == 200, f"{code} {raw[:120]!r}")
            code, said, errors = speak(server)
            loaded = server.active_gib()
            step(
                "speech to speech",
                code == 200 and not errors and said[:1].isdigit(),
                f"{code} audio/text={said[:100]!r} {errors} active={loaded:.1f} GiB",
            )
            first = said.split(" ", 1)[-1]
            code, again, errors = speak(
                server,
                [
                    {"role": "user", "content": "Say hello in one short sentence."},
                    {"role": "assistant", "content": first},
                ],
            )
            step(
                "second spoken turn",
                code == 200 and not errors and again[:1].isdigit(),
                f"{code} audio/text={again[:100]!r} {errors}",
            )
            code, raw = server.call(f"/v1/models/unload/{omni}", {})
            time.sleep(3)
            after = server.active_gib()
            step(
                "unload gives memory back",
                code == 200 and after < base + 1.0,
                f"{code} before={base:.2f} loaded={loaded:.2f} after={after:.2f} GiB",
            )
            code, said, _ = speak(server)
            step("no old model served", code == 503, f"{code} {said[:80]!r}")

            code, raw = server.call("/v1/models/load", {"model": vision})
            step("load vision", code == 200, f"{code} {raw[:120]!r}")
            heard = realtime_picture(port, vision)
            step("realtime picture", "red" in heard.lower(), repr(heard[:120]))
            server.call(f"/v1/models/unload/{vision}", {})

            code, raw = server.call("/v1/models/load", {"model": image})
            step("load image", code == 200, f"{code} {raw[:120]!r}")
            # the control: what the same 40-step picture takes when nobody leaves, and that a finished picture is logged
            t0 = time.time()
            code, raw = server.call(
                "/v1/images/generations",
                {"model": image, "prompt": "control a lake", "num_inference_steps": 40},
            )
            full = time.time() - t0
            logged = "prompt='control" in log.read_text(errors="replace")
            step(
                "control picture",
                code == 200 and logged and full > 20,
                f"{code} 40 steps took {full:.1f}s, logged={logged}",
            )
            leave_a_picture(port, image, 8.0)
            t0 = time.time()
            code, raw = server.call(
                "/v1/images/generations",
                {"model": image, "prompt": "after", "num_inference_steps": 2},
            )
            waited = time.time() - t0
            finished = "prompt='cancelme" in log.read_text(errors="replace")
            # still running, it would hold the engine for the rest of its 40 steps (full - 8 s)
            step(
                "a left picture stops",
                code == 200 and not finished and waited < (full - 8) / 2,
                f"next picture {code} after {waited:.1f}s of {full - 8:.1f}s left; cancelled one finished={finished}",
            )
        except Exception as exc:  # noqa: BLE001 - report, then fail
            step("run", False, f"{type(exc).__name__}: {exc}")
        finally:
            proc.send_signal(signal.SIGKILL)
            proc.wait()
            if failed and log.exists():
                print("--- server log tail ---")
                print("\n".join(log.read_text(errors="replace").splitlines()[-60:]))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
