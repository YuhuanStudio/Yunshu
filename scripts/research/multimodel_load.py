"""Mixed load on every modality of a multi-model engine at once (console evidence for several loaded models).

    python scripts/research/multimodel_load.py --engine http://127.0.0.1:18990 --seconds 900 \
        --llm Qwen3.5-0.8B-MLX-bf16 --vlm gemma-4-e2b-it-4bit --embed Qwen3-Embedding-0.6B \
        --asr whisper-small-mlx --tts Kokoro-82M-bf16 --image Z-Image-Turbo-MLX-4bit

One thread per modality, each looping until the deadline; every call's outcome is counted and printed
at the end (``complete: true`` only when every modality answered at least once).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import struct
import threading
import time
import urllib.request
import uuid
import zlib
from collections import Counter


def _post(url: str, body: dict, timeout: float = 600.0) -> bytes:
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _png(w: int = 96, h: int = 96) -> bytes:
    rows = b"".join(
        b"\x00" + b"".join(bytes((x * 255 // w, y * 255 // h, 160)) for x in range(w))
        for y in range(h)
    )

    def chunk(t: bytes, d: bytes) -> bytes:
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _multipart(
    fields: dict[str, str], name: str, fname: str, data: bytes
) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(
            f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        )
    out.write(
        f'--{b}\r\nContent-Disposition: form-data; name="{name}"; filename="{fname}"\r\n'
        "Content-Type: audio/wav\r\n\r\n".encode()
    )
    out.write(data + f"\r\n--{b}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={b}"


def _tone_wav(seconds: float = 3.0, rate: int = 16000) -> bytes:
    """A local fallback upload for transcription, so it runs even when speech synthesis is not available."""
    import math
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(
            b"".join(
                struct.pack("<h", int(3000 * math.sin(2 * math.pi * 220 * i / rate)))
                for i in range(int(seconds * rate))
            )
        )
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument(
        "--summary",
        help="file rewritten every 10 s with the counts so far (the job may kill this process)",
    )
    for m in ("llm", "vlm", "embed", "asr", "tts", "image"):
        ap.add_argument(f"--{m}")
    a = ap.parse_args()
    base = a.engine.rstrip("/")
    deadline = time.time() + a.seconds
    ok: Counter = Counter()
    bad: Counter = Counter()
    last_err: dict[str, str] = {}
    wav: dict[str, bytes] = {
        "a": _tone_wav()
    }  # replaced by real speech once synthesis answered
    png_b64 = base64.b64encode(_png()).decode()

    def loop(kind: str, fn, pause: float) -> None:
        i = 0
        while time.time() < deadline:
            try:
                fn(i)
                ok[kind] += 1
            except Exception as e:  # noqa: BLE001 - evidence driver: count and keep going
                bad[kind] += 1
                last_err[kind] = f"{type(e).__name__}: {e}"[:300]
                time.sleep(3)
            i += 1
            time.sleep(pause)

    def llm(i: int) -> None:
        def one(k: int) -> None:
            body = {
                "model": a.llm,
                "max_tokens": 160,
                "stream": True,
                "messages": [
                    {
                        "role": "user",
                        "content": f"Write story {i}.{k} about a lighthouse keeper.",
                    }
                ],
            }
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                json.dumps(body).encode(),
                {"content-type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as r:
                r.read()

        ths = [threading.Thread(target=one, args=(k,)) for k in range(3)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()

    def vlm(i: int) -> None:
        body = {
            "model": a.vlm,
            "max_tokens": 80,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Describe this picture in one sentence.",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64," + png_b64},
                        },
                    ],
                }
            ],
        }
        _post(f"{base}/v1/chat/completions", body)

    def embed(i: int) -> None:
        _post(
            f"{base}/v1/embeddings",
            {
                "model": a.embed,
                "input": [f"sentence {i} number {j} about the sea" for j in range(32)],
            },
        )

    def tts(i: int) -> None:
        wav["a"] = _post(
            f"{base}/v1/audio/speech",
            {
                "model": a.tts,
                "input": "The lighthouse keeper climbed the stairs and lit the lamp. "
                * 2,
                "voice": "af_heart",
                "response_format": "wav",
            },
        )

    def asr(i: int) -> None:
        body, ctype = _multipart(
            {"model": a.asr, "response_format": "json"}, "file", "a.wav", wav["a"]
        )
        req = urllib.request.Request(
            f"{base}/v1/audio/transcriptions", body, {"content-type": ctype}
        )
        urllib.request.urlopen(req, timeout=600).read()

    def image(i: int) -> None:
        _post(
            f"{base}/v1/images/generations",
            {
                "model": a.image,
                "prompt": f"a lighthouse at dusk, picture {i}",
                "size": "512x512",
                "n": 1,
                "response_format": "b64_json",
            },
            timeout=1200,
        )

    table = (
        ("llm", llm, 1.0),
        ("vlm", vlm, 3.0),
        ("embed", embed, 0.5),
        ("tts", tts, 4.0),
        ("asr", asr, 3.0),
        ("image", image, 10.0),
    )

    def write_summary(final: bool = False) -> None:
        if a.summary:
            with open(a.summary, "w") as fh:
                json.dump(
                    {
                        "t": time.time(),
                        "final": final,
                        "ok": ok,
                        "bad": bad,
                        "last_error": last_err,
                    },
                    fh,
                    indent=1,
                )

    def ticker() -> None:
        while time.time() < deadline:
            write_summary()
            time.sleep(10)

    threading.Thread(target=ticker, daemon=True).start()
    plan = [(k, f, p) for k, f, p in table if getattr(a, k)]
    ths = [threading.Thread(target=loop, args=p, daemon=True) for p in plan]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    write_summary(final=True)
    print(json.dumps({"ok": ok, "bad": bad, "last_error": last_err}, indent=1))
    print(
        "complete: "
        + (
            "true"
            if all(ok[k] > 0 for k, _, _ in plan)
            else "false (a modality never answered)"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
