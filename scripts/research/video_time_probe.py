"""SPEC-144 step 3: does a model answer a question about WHEN something happens in a clip?

A synthetic clip carries one coloured card at three known seconds and nothing at the two seconds between them.
Five questions ask what is shown at second 2, 6, 10, 14 and 18, and each is asked twice: once with the clip alone
(the processor that takes whole videos) and once with a picture beside it, which is the request shape that makes
every model fall back to frame images — the path SPEC-144 repaired.

Prints ``VIDEO_RESULT {json}``; exits 1 when no answer came back for either shape.

    gpuq submit -- env PYTHONPATH=python python scripts/research/video_time_probe.py MODEL OUT_DIR
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

# second -> BGR of the card on the frame at that second (0,0,0: no card, a white frame)
CARDS = {
    2: (0, 0, 255),
    6: (255, 255, 255),
    10: (0, 255, 0),
    14: (255, 255, 255),
    18: (255, 0, 0),
}
NAMES = {
    (0, 0, 255): "red",
    (255, 255, 255): "nothing",
    (0, 255, 0): "green",
    (255, 0, 0): "blue",
}
SECONDS = (2, 6, 10, 14, 18)


def make_clip(path: Path, seconds: int = 20, fps: int = 10, size: int = 224) -> None:
    """One card per marked second, the frame in between white: the card is on for a whole second."""
    import cv2
    import numpy as np

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    for frame in range(seconds * fps):
        second = frame // fps
        colour = CARDS.get(second, (255, 255, 255))
        img = np.full((size, size, 3), 255, dtype=np.uint8)
        if colour != (255, 255, 255):
            cv2.rectangle(img, (40, 70), (184, 154), colour, -1)
        w.write(img)
    w.release()


def _png(path: Path, size: int = 64) -> str:
    """A plain grey picture, so the request has an image beside the clip."""
    import base64

    import cv2
    import numpy as np

    img = np.full((size, size, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


async def ask(eng, messages: list[dict]) -> dict:
    out = await eng.generate(
        messages=messages, max_tokens=96, temperature=0.0, seed=0, enable_thinking=False
    )
    return {
        "text": str(out.get("text", "")).strip(),
        "tokens": out.get("completion_tokens") or out.get("usage", {}),
    }


async def run(model: str, out: Path) -> dict:
    from yunshu_engine.engine import Engine

    out.mkdir(parents=True, exist_ok=True)
    # the clip has to live where a request may read it from: the media dir, not the output dir
    from yunshu_engine.paths import media_dir

    media = Path(media_dir())  # where a file:// medium is allowed to live
    media.mkdir(parents=True, exist_ok=True)
    clip = media / "s144_clip.mp4"
    make_clip(clip)
    url = f"file://{clip}"
    eng = Engine(model)
    await asyncio.to_thread(eng.load)
    result: dict = {
        "model": model,
        "clip": str(clip),
        "clip_bytes": clip.stat().st_size,
        "expected": {str(s): NAMES[c] for s, c in CARDS.items()},
    }
    # "no_video" is the control: if the model names a colour there too, the clip never reached it
    for shape in ("no_video", "clip_alone", "clip_with_a_picture"):
        answers = {}
        for second in SECONDS:
            parts: list[dict] = [
                {
                    "type": "text",
                    "text": f"What colour is the card shown at second {second} of the clip? Say the colour.",
                }
            ]
            if shape == "clip_with_a_picture":
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": _png(media / "s144_grey.png")},
                    }
                )
            if shape != "no_video":
                parts.append({"type": "video_url", "video_url": {"url": url}})
            answers[str(second)] = await ask(eng, [{"role": "user", "content": parts}])
        result[shape] = answers
    return result


def main() -> int:
    model, out = sys.argv[1], Path(sys.argv[2])
    result = asyncio.run(run(model, out))
    print("VIDEO_RESULT " + json.dumps(result, ensure_ascii=False))
    got = [
        a["text"]
        for shape in ("no_video", "clip_alone", "clip_with_a_picture")
        for a in result[shape].values()
    ]
    return 0 if got and all(g.strip() for g in got) else 1


if __name__ == "__main__":
    sys.exit(main())
