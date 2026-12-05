"""Binary request fixtures, generated in the executor so no file lives on disk.

A multipart ``files`` entry of an ``http_case`` step takes ``gen`` instead of ``content``:

    gen = {kind = "wav", seconds = 1, rate = 16000, freq = 440, amp = 0.3}   # 16-bit mono sine
    gen = {kind = "wav", seconds = 1, rate = 16000, silent = true}           # every sample zero
    gen = {kind = "wav", seconds = 1, rate = 16000, corrupt = "magic"}       # RIFF magic replaced
    gen = {kind = "wav", seconds = 1, rate = 16000, corrupt = "truncated"}   # data chunk claims more bytes than follow
    gen = {kind = "png", width = 8, height = 8, rgb = [255, 0, 0]}          # one flat colour
    gen = {kind = "bytes", hex = "00ff10"}                                    # arbitrary bytes
    gen = {kind = "speech", text = "the secret word is red", rate = 16000}    # macOS `say`: a spoken WAV with known words

``build`` returns the bytes; ``validate`` rejects a malformed generator when the spec is loaded.
"""

from __future__ import annotations

import binascii
import math
import struct
import zlib
from typing import Any, cast

KINDS = {
    "wav": {"seconds", "rate", "freq", "amp", "silent", "corrupt"},
    "png": {"width", "height", "rgb"},
    "bytes": {"hex"},
    "speech": {"text", "rate", "voice"},
    "mp4": {"colours", "seconds", "fps", "width", "height"},
}
CORRUPT = ("magic", "truncated")
COLOURS = {
    "red": (220, 30, 30),
    "green": (30, 200, 30),
    "blue": (30, 30, 220),
    "yellow": (230, 220, 30),
    "white": (250, 250, 250),
    "black": (5, 5, 5),
}
MAX_SECONDS = 60
RATES = (8000, 11025, 16000, 22050, 24000, 44100, 48000)
MAX_SIDE = 1024
MAX_BYTES = 1 << 20


def validate(gen, where: str) -> None:
    if not isinstance(gen, dict) or gen.get("kind") not in KINDS:
        raise ValueError(f"{where}: gen.kind must be one of {sorted(KINDS)}")
    extra = set(gen) - KINDS[gen["kind"]] - {"kind"}
    if extra:
        raise ValueError(f"{where}: gen.{gen['kind']} takes no {sorted(extra)}")
    if gen["kind"] == "wav":
        if not 0 < gen.get("seconds", 1) <= MAX_SECONDS:
            raise ValueError(f"{where}: gen.seconds must be in (0, {MAX_SECONDS}]")
        if gen.get("rate", 16000) not in RATES:
            raise ValueError(f"{where}: gen.rate must be one of {RATES}")
        if gen.get("corrupt", None) not in (None, *CORRUPT):
            raise ValueError(f"{where}: gen.corrupt must be one of {CORRUPT}")
        if gen.get("silent") and gen.get("corrupt"):
            raise ValueError(
                f"{where}: gen.silent and gen.corrupt are separate fixtures"
            )
    elif gen["kind"] == "png":
        for side in ("width", "height"):
            v = gen.get(side, 8)
            if not (
                isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= MAX_SIDE
            ):
                raise ValueError(
                    f"{where}: gen.{side} must be an integer in [1, {MAX_SIDE}]"
                )
        rgb = gen.get("rgb", [255, 255, 255])
        if not (
            isinstance(rgb, list)
            and len(rgb) == 3
            and all(isinstance(c, int) and 0 <= c <= 255 for c in rgb)
        ):
            raise ValueError(f"{where}: gen.rgb is three integers in [0, 255]")
    elif gen["kind"] == "speech":
        t = gen.get("text")
        if not isinstance(t, str) or not t.strip() or len(t) > 400:
            raise ValueError(
                f"{where}: gen.text is a non-empty string of at most 400 characters"
            )
        if gen.get("rate", 16000) not in RATES:
            raise ValueError(f"{where}: gen.rate must be one of {RATES}")
    elif gen["kind"] == "mp4":
        cols = gen.get("colours")
        if not (
            isinstance(cols, list)
            and 1 <= len(cols) <= 8
            and all(
                isinstance(c, list)
                and len(c) == 3
                and all(isinstance(v, int) and 0 <= v <= 255 for v in c)
                for c in cols
            )
        ):
            raise ValueError(f"{where}: gen.colours is one to eight [r, g, b] lists")
        if not 0 < gen.get("seconds", 1) <= 10:
            raise ValueError(f"{where}: gen.seconds (per colour) must be in (0, 10]")
        if not (isinstance(gen.get("fps", 8), int) and 1 <= gen.get("fps", 8) <= 30):
            raise ValueError(f"{where}: gen.fps must be an integer in [1, 30]")
        for side in ("width", "height"):
            v = gen.get(side, 256)
            if not (isinstance(v, int) and not isinstance(v, bool) and 64 <= v <= 1024):
                raise ValueError(
                    f"{where}: gen.{side} must be an integer in [64, 1024]"
                )
    elif gen["kind"] == "bytes":
        h = gen.get("hex")
        if not isinstance(h, str) or len(h) % 2 or len(h) // 2 > MAX_BYTES:
            raise ValueError(f"{where}: gen.hex is an even-length hex string")
        try:
            bytes.fromhex(h)
        except ValueError as exc:
            raise ValueError(f"{where}: gen.hex is not hex: {exc}") from exc


def build(gen: dict) -> bytes:
    if gen["kind"] == "wav":
        return _wav(
            float(gen.get("seconds", 1)),
            int(gen.get("rate", 16000)),
            float(gen.get("freq", 440)),
            float(gen.get("amp", 0.3)),
            bool(gen.get("silent")),
            gen.get("corrupt"),
        )
    if gen["kind"] == "png":
        return _png(
            int(gen.get("width", 8)),
            int(gen.get("height", 8)),
            bytes(gen.get("rgb", [255, 255, 255])),
        )
    if gen["kind"] == "mp4":
        return _mp4(
            [tuple(c) for c in gen["colours"]],
            float(gen.get("seconds", 1)),
            int(gen.get("fps", 8)),
            int(gen.get("width", 256)),
            int(gen.get("height", 256)),
        )
    if gen["kind"] == "speech":
        return _speech(gen["text"], int(gen.get("rate", 16000)), gen.get("voice"))
    return bytes.fromhex(gen["hex"])


def _mp4(
    colours: list[tuple[int, int, int]],
    seconds: float,
    fps: int,
    width: int,
    height: int,
) -> bytes:
    """A silent MP4 (mp4v) whose whole frame shows each colour in turn for ``seconds``: a clip whose content the
    answer to "which colours, in what order" depends on."""
    import tempfile
    from pathlib import Path

    import cv2
    import numpy as np

    with tempfile.TemporaryDirectory(prefix="verify-mp4-") as d:
        out = Path(d) / "c.mp4"
        w = cv2.VideoWriter(
            str(out),
            cast(Any, cv2).VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (width, height),
        )
        if not w.isOpened():
            raise RuntimeError("OpenCV cannot write an mp4v video here")
        for r, g, b in colours:
            frame = np.empty((height, width, 3), np.uint8)
            frame[:] = (b, g, r)  # OpenCV is BGR
            for _ in range(max(1, int(round(seconds * fps)))):
                w.write(frame)
        w.release()
        return out.read_bytes()


def _speech(text: str, rate: int, voice: str | None) -> bytes:
    """A spoken 16-bit mono WAV of ``text`` from the macOS speech synthesizer (offline, deterministic per voice)."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    say = shutil.which("say")
    if say is None:
        raise RuntimeError("the speech fixture needs the macOS `say` command")
    with tempfile.TemporaryDirectory(prefix="verify-say-") as d:
        out = Path(d) / "s.wav"
        cmd = [
            say,
            *(["-v", voice] if voice else []),
            "-o",
            str(out),
            "--file-format=WAVE",
            f"--data-format=LEI16@{rate}",
            text,
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
        return out.read_bytes()


def _wav(
    seconds: float,
    rate: int,
    freq: float,
    amp: float,
    silent: bool,
    corrupt: str | None,
) -> bytes:
    n = int(round(seconds * rate))
    if silent:
        samples = [0] * n
    else:
        scale = max(0.0, min(amp, 1.0)) * 32767
        samples = [
            int(scale * math.sin(2 * math.pi * freq * i / rate)) for i in range(n)
        ]
    data = struct.pack(f"<{n}h", *samples)
    fmt = struct.pack("<HHIIHH", 1, 1, rate, rate * 2, 2, 16)  # PCM, mono, 16 bit
    body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )
    riff = b"RIFF" + struct.pack("<I", len(body)) + body
    if corrupt == "magic":
        return b"JUNK" + riff[4:]
    if (
        corrupt == "truncated"
    ):  # the header still declares every sample; half the data is cut off
        return riff[: len(riff) - len(data) // 2]
    return riff


def _png(width: int, height: int, rgb: bytes) -> bytes:
    raw = b"".join(b"\x00" + rgb * width for _ in range(height))

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", binascii.crc32(kind + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(
        ">IIBBBBB", width, height, 8, 2, 0, 0, 0
    )  # 8 bit, RGB, no interlace
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
