"""Omni video input on the real checkpoint: a synthetic clip (a red square moving left to right) through OmniEngine.stream(video_path=...).

Prints ``VIDEO_RESULT {json}``; exit 1 when no text, no audio, or the video placeholder tokens never reached the Thinker.

    gpuq submit -- env PYTHONPATH=python python scripts/research/omni_video_probe.py MODEL OUT_DIR
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path


def make_clip(path: Path, frames: int = 16, size: int = 224, fps: int = 4) -> None:
    import cv2
    import numpy as np

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    for i in range(frames):
        img = np.full((size, size, 3), 255, dtype=np.uint8)
        x = int(i * (size - 40) / (frames - 1))
        cv2.rectangle(img, (x, 90), (x + 40, 130), (0, 0, 255), -1)
        w.write(img)
    w.release()


async def run(model: str, out: Path) -> dict:
    from yunshu_engine import engagement
    from yunshu_engine.omni_engine import OmniEngine

    out.mkdir(parents=True, exist_ok=True)
    clip = out / "clip.mp4"
    make_clip(clip)
    eng = OmniEngine(model)
    await eng.aload()
    seen: list[int] = []
    inner = eng._runner.aiter_tokens

    def spy(ids, *a, **kw):
        tc = eng.model.config.thinker_config
        seen.append(sum(1 for t in ids if t == tc.video_token_id))
        return inner(ids, *a, **kw)

    eng._runner.aiter_tokens = spy  # type: ignore[method-assign]
    text, audio = [], 0
    async for ch in eng.stream(
        "Describe what moves in this video in one short sentence.",
        video_path=str(clip),
        thinker_max_new_tokens=48,
    ):
        if ch.kind == "text":
            text.append(ch.data)
        elif ch.kind == "audio":
            audio += 1
    res = {
        "text": "".join(text),
        "audio_chunks": audio,
        "video_tokens_in_prompt": seen,
        "counters": {k: v["count"] for k, v in engagement.snapshot().items()},
    }
    await eng.aclose()
    return res


def main() -> int:
    res = asyncio.run(run(sys.argv[1], Path(sys.argv[2])))
    print("VIDEO_RESULT " + json.dumps(res, sort_keys=True), flush=True)
    ok = (
        bool(res["text"])
        and res["audio_chunks"] > 0
        and any(res["video_tokens_in_prompt"])
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
