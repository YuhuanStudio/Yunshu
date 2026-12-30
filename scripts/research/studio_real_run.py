"""Real-engine check of the wire calls the console's Studio makes, with small models, on the M3 helper.

Run through ``scripts/dev/m3run`` (never directly):

    scripts/dev/m3run --model Z-Image-Turbo-MLX-4bit --model Kokoro-82M-bf16 --model Qwen3-ASR-1.7B-bf16 \
        --model GLM-OCR-bf16 --model Qwen3-Embedding-0.6B --model Qwen3-Reranker-0.6B \
        -- python scripts/research/studio_real_run.py --hold 900

It starts one multi-model server on a port in 18990-18999, loads each small model through ``/v1/models/load`` (the
route the console uses), makes the same requests the Studio sends (the stream and plain image routes, edit with a
reference, speech stream and WAV, transcription of that speech, OCR of a rendered text image, embeddings, rerank,
voices) and prints one line per call. The first failing call exits nonzero at once. With ``--hold N`` the server
stays up N more seconds (or until the file ``studio-stop`` exists in the working directory) so a browser can use it
through an ssh tunnel; the server is killed with kill -9 on every exit path.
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

import argparse
import atexit
import base64
import json
import os
import signal
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path


def models_by_kind(status: dict) -> dict[str, list[str]]:
    """Model ids per engine kind, from ``/v1/yunshu/status``."""
    out: dict[str, list[str]] = {}
    for m in status.get("models", []):
        out.setdefault(str(m.get("kind", "")).lower(), []).append(str(m["id"]))
    return out


def parse_sse(text: str) -> list[object]:
    """The JSON payloads of a server-sent stream; ``[DONE]`` becomes the string ``"[DONE]"``."""
    events: list[object] = []
    for block in text.split("\n\n"):
        for line in block.split("\n"):
            if line.startswith("data:"):
                raw = line[5:].strip()
                events.append("[DONE]" if raw == "[DONE]" else json.loads(raw))
    return events


def png_size(data: bytes) -> tuple[int, int] | None:
    """Width and height of a PNG, or None when it is not one."""
    if data[:8] != b"\x89PNG\r\n\x1a\n" or len(data) < 24:
        return None
    return struct.unpack(">II", data[16:24])


def text_png(text: str, w: int = 480, h: int = 120) -> bytes:
    """A white PNG with black block text drawn by PIL when present, else a plain page (the OCR step then reports it)."""
    try:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (w, h), "white")
        ImageDraw.Draw(img).text((16, 40), text, fill="black")
        import io

        buf = io.BytesIO()
        img.save(buf, "PNG")
        return buf.getvalue()
    except Exception:
        raw = b"".join(b"\x00" + b"\xff\xff\xff" * w for _ in range(h))

        def chunk(t: bytes, d: bytes) -> bytes:
            c = struct.pack(">I", len(d)) + t + d
            return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b"")
        )


class Api:
    def __init__(self, port: int) -> None:
        self.base = f"http://127.0.0.1:{port}"

    def call(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict | None = None,
        timeout: int = 600,
    ) -> tuple[int, bytes, float]:
        req = urllib.request.Request(
            self.base + path, data=body, method=method, headers=headers or {}
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read(), time.time() - t0
        except urllib.error.HTTPError as e:
            return e.code, e.read(), time.time() - t0

    def json(
        self,
        path: str,
        payload: dict | None = None,
        method: str | None = None,
        timeout: int = 600,
    ) -> tuple[int, object, float]:
        body = json.dumps(payload).encode() if payload is not None else None
        code, data, dt = self.call(
            method or ("POST" if payload is not None else "GET"),
            path,
            body,
            {"Content-Type": "application/json"} if body else {},
            timeout,
        )
        try:
            return code, json.loads(data), dt
        except Exception:
            return code, data[:200], dt

    def multipart(
        self,
        path: str,
        fields: dict[str, str],
        files: list[tuple[str, str, bytes, str]],
    ) -> tuple[int, bytes, float]:
        boundary = "----studio" + str(int(time.time() * 1000))
        parts: list[bytes] = []
        for k, v in fields.items():
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
            )
        for name, fname, data, ctype in files:
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{fname}"\r\nContent-Type: {ctype}\r\n\r\n'.encode()
                + data
                + b"\r\n"
            )
        parts.append(f"--{boundary}--\r\n".encode())
        return self.call(
            "POST",
            path,
            b"".join(parts),
            {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument(
        "--hold",
        type=int,
        default=0,
        help="keep the server up this many seconds after the checks",
    )
    args = ap.parse_args()
    if not 18990 <= args.port <= 18999:
        print("port must be in 18990-18999")
        return 2
    models_dir = os.environ.get("M3_MODELS")
    if not models_dir or not Path(models_dir).is_dir():
        print("M3_MODELS is not set: run this through scripts/dev/m3run")
        return 2
    env = {
        **_hermetic.scrub()[0],
        "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "python"),
    }
    log = open("studio-server.log", "w")  # noqa: SIM115 - held for the server lifetime
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "--models-dir",
            models_dir,
            "-p",
            str(args.port),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=_hermetic.server_env(declared=env),
    )

    def stop(*_a: object) -> None:
        if server.poll() is None:
            os.kill(server.pid, signal.SIGKILL)

    atexit.register(stop)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: (stop(), os._exit(130)))
    api = Api(args.port)
    for _ in range(240):
        if server.poll() is not None:
            print("server died:\n" + Path("studio-server.log").read_text()[-2000:])
            return 3
        try:
            if api.call("GET", "/health", timeout=2)[0] == 200:
                break
        except Exception:
            time.sleep(1)
    else:
        print("server did not become healthy")
        return 3

    def step(name: str, ok: bool, detail: str) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}", flush=True)
        if not ok:
            sys.exit(1)

    code, status, _ = api.json("/v1/yunshu/status")
    kinds = models_by_kind(status) if isinstance(status, dict) else {}
    print("kinds:", json.dumps(kinds))
    pick = {
        k: (kinds.get(k) or [None])[0]
        for k in ("image_gen", "tts", "asr", "ocr", "embedding", "reranker")
    }
    for mid in pick.values():
        if mid:
            code, body, dt = api.json("/v1/models/load", {"model": mid}, timeout=900)
            step(f"load {mid}", code == 200, f"{code} {dt:.1f}s")
    if pick["image_gen"]:
        m = pick["image_gen"]
        code, data, dt = api.call(
            "POST",
            "/v1/images/generations/stream",
            json.dumps(
                {
                    "model": m,
                    "prompt": "a red apple",
                    "size": "512x512",
                    "n": 1,
                    "preview_interval": 1,
                    "response_format": "b64_json",
                }
            ).encode(),
            {"Content-Type": "application/json"},
        )
        ev = parse_sse(data.decode()) if code == 200 else []
        finals = [e for e in ev if isinstance(e, dict) and e.get("is_final")]
        step(
            "image stream",
            code == 200 and len(finals) == 1,
            f"{code} {dt:.1f}s events={len(ev)} previews={sum(1 for e in ev if isinstance(e, dict) and e.get('is_preview'))}",
        )
        png = base64.b64decode(finals[0]["image"])
        step("image stream png", png_size(png) == (512, 512), f"{png_size(png)}")
        code, body, dt = api.json(
            "/v1/images/generations",
            {
                "model": m,
                "prompt": "a blue cup",
                "size": "512x512",
                "n": 2,
                "response_format": "b64_json",
            },
        )
        step("image n=2", code == 200 and len(body["data"]) == 2, f"{code} {dt:.1f}s")  # type: ignore[index]
        code, data, dt = api.multipart(
            "/v1/images/edits",
            {
                "model": m,
                "prompt": "make it green",
                "size": "512x512",
                "response_format": "b64_json",
            },
            [("image", "ref.png", png, "image/png")],
        )
        step(
            "image edit",
            code == 200,
            f"{code} {dt:.1f}s {data[:120]!r}" if code != 200 else f"{code} {dt:.1f}s",
        )
        code, body, dt = api.json(
            "/v1/images/variations",
            {
                "model": m,
                "image": base64.b64encode(png).decode(),
                "size": "512x512",
                "n": 1,
                "response_format": "b64_json",
            },
        )
        step("image variation", code == 200, f"{code} {dt:.1f}s")
    wav = b""
    if pick["tts"]:
        m = pick["tts"]
        code, body, dt = api.json("/v1/audio/voices")
        step(
            "voices",
            code == 200,
            f"{code} {len(body.get('data', []))} voices"
            if isinstance(body, dict)
            else f"{code}",
        )
        voice = (
            (body["data"][0]["id"])
            if isinstance(body, dict) and body.get("data")
            else "alloy"
        )
        code, data, dt = api.call(
            "POST",
            "/v1/audio/speech/stream",
            json.dumps(
                {"model": m, "input": "Hello from the studio check.", "voice": voice}
            ).encode(),
            {"Content-Type": "application/json"},
        )
        ev = parse_sse(data.decode()) if code == 200 else []
        types = [e.get("type") for e in ev if isinstance(e, dict)]
        step(
            "speech stream",
            code == 200 and "header" in types and "audio" in types,
            f"{code} {dt:.1f}s {types[:6]}",
        )
        code, wav, dt = api.call(
            "POST",
            "/v1/audio/speech",
            json.dumps(
                {
                    "model": m,
                    "input": "Hello from the studio check.",
                    "voice": voice,
                    "response_format": "wav",
                }
            ).encode(),
            {"Content-Type": "application/json"},
        )
        step(
            "speech wav",
            code == 200 and wav[:4] == b"RIFF",
            f"{code} {dt:.1f}s {len(wav)} bytes",
        )
    if pick["asr"] and wav:
        code, data, dt = api.multipart(
            "/v1/audio/transcriptions",
            {"model": pick["asr"], "response_format": "verbose_json"},
            [("file", "clip.wav", wav, "audio/wav")],
        )
        body = json.loads(data) if code == 200 else {}
        step(
            "transcribe",
            code == 200 and "text" in body,
            f"{code} {dt:.1f}s text={body.get('text', '')[:60]!r} segments={len(body.get('segments', []))}",
        )
    if pick["ocr"]:
        code, data, dt = api.multipart(
            "/v1/ocr",
            {"model": pick["ocr"]},
            [("file", "page.png", text_png("INVOICE 0042 TOTAL 128.00"), "image/png")],
        )
        body = json.loads(data) if code == 200 else {}
        step(
            "ocr",
            code == 200 and isinstance(body.get("text"), str),
            f"{code} {dt:.1f}s text={body.get('text', '')[:60]!r}",
        )
    if pick["embedding"]:
        code, body, dt = api.json(
            "/v1/embeddings",
            {
                "model": pick["embedding"],
                "input": ["reset password", "resetting your password", "bake bread"],
            },
        )
        step(
            "embeddings",
            code == 200 and len(body["data"]) == 3,
            f"{code} {dt:.1f}s dims={len(body['data'][0]['embedding'])}",
        )  # type: ignore[index]
    if pick["reranker"]:
        code, body, dt = api.json(
            "/v1/rerank",
            {
                "model": pick["reranker"],
                "query": "reset password",
                "documents": ["bake bread", "resetting your password"],
            },
        )
        step(
            "rerank",
            code == 200 and body["results"][0]["index"] in (0, 1),
            f"{code} {dt:.1f}s {body['results']}",
        )  # type: ignore[index]
    print("CHECKS PASSED", flush=True)
    if args.hold:
        print(
            f"HOLD port={args.port} for {args.hold}s (touch studio-stop to end)",
            flush=True,
        )
        end = time.time() + args.hold
        while time.time() < end and not Path("studio-stop").exists():
            time.sleep(2)
            if int(end - time.time()) % 30 == 0:
                print("holding", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
