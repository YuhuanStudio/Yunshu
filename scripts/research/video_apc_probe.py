"""SPEC-144 round 2 item 1: does the served prefix cache tell two clips of the same length apart?

Two clips of exactly the same length, frame count and resolution carry different coloured cards, so they decode to
the same number of frames at the same seconds but of different pixels. Each is asked twice, back to back, in both
request shapes: the native one (a processor that takes whole videos) and the frames-as-images one (a picture beside
the clip, which makes every model fall back to frame images — the path SPEC-144 repaired). The prompt token count
and the cached token count of every request are recorded, so "the same clip twice is a hit and another clip of the
same length is not" is a measured number rather than a claim.

Prints ``APC_RESULT {json}``; exits 1 when a request came back with no prompt tokens.

    gpuq submit -- env PYTHONPATH=python python scripts/research/video_apc_probe.py MODEL OUT_DIR
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

SIZE = 224
SECONDS = 20
FPS = 10
# clip A: cards at 2, 6 and 10 seconds. Clip B: the same three frames' worth of length, different colours.
CARDS = {
    "a": {2: (0, 0, 255), 6: (0, 255, 0), 10: (255, 0, 0)},
    "b": {2: (255, 0, 255), 6: (0, 255, 255), 10: (255, 255, 0)},
}
WHITE = (255, 255, 255)


def make_clip(path: Path, which: str) -> None:
    """One card per marked second, a white frame in between: same length, same fps, same size as the other clip."""
    import cv2
    import numpy as np

    cards = CARDS[which]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (SIZE, SIZE)
    )
    for frame in range(SECONDS * FPS):
        img = np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)
        colour = cards.get(frame // FPS)
        if colour is not None:
            cv2.rectangle(img, (40, 70), (184, 154), colour, -1)
        writer.write(img)
    writer.release()


def _grey_png(path: Path) -> str:
    """A plain grey picture, so the request has an image beside the clip (and takes the frames path)."""
    import base64

    import cv2
    import numpy as np

    ok, buf = cv2.imencode(".png", np.full((64, 64, 3), 128, dtype=np.uint8))
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


QUESTION = (
    "How long is the clip in seconds, and what colour is the card shown at second 6? "
    "Answer with the number and the colour."
)


async def ask(eng, messages: list[dict]) -> dict:
    out = await eng.generate(
        messages=messages, max_tokens=16, temperature=0.0, seed=0, enable_thinking=False
    )
    return {
        "prompt_tokens": out.get("prompt_tokens"),
        "cached_tokens": out.get("cached_tokens"),
        "text": (out.get("text") or "").strip(),
    }


def _question(clip: str) -> list[dict]:
    """The native shape: a clip on its own, handed to a processor that takes whole videos."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": QUESTION},
                {"type": "video_url", "video_url": {"url": clip}},
            ],
        }
    ]


def _with_picture(clip: str, grey: str) -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": QUESTION},
                {"type": "image_url", "image_url": {"url": grey}},
                {"type": "video_url", "video_url": {"url": clip}},
            ],
        }
    ]


async def run(model: str, out: Path) -> dict:
    from yunshu_engine.engine import Engine
    from yunshu_engine.paths import media_dir

    out.mkdir(parents=True, exist_ok=True)
    media = Path(media_dir())  # where a file:// medium is allowed to live
    media.mkdir(parents=True, exist_ok=True)
    grey = _grey_png(media / "s144_apc_grey.png")
    clips = {}
    for which in ("a", "b"):
        clip = media / f"s144_apc_{which}.mp4"
        make_clip(clip, which)
        clips[which] = (f"file://{clip}", clip.stat().st_size)

    eng = Engine(model)
    await asyncio.to_thread(eng.load)
    result: dict = {
        "model": model,
        "clips": {k: {"bytes": v[1]} for k, v in clips.items()},
        "requests": {},
    }
    for shape, build in (
        ("clip_alone", lambda c: _question(c)),
        ("clip_with_a_picture", lambda c: _with_picture(c, grey)),
    ):
        rows = []
        for which in (
            "a",
            "a",
            "b",
        ):  # the same clip twice, then another clip of the same length
            url, _ = clips[which]
            rows.append({"clip": which, **(await ask(eng, build(url)))})
        result["requests"][shape] = rows
    return result


def main() -> int:
    model, out = sys.argv[1], Path(sys.argv[2])
    result = asyncio.run(run(model, out))
    print("APC_RESULT " + json.dumps(result, ensure_ascii=False))
    ok = all(r["prompt_tokens"] for rows in result["requests"].values() for r in rows)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
