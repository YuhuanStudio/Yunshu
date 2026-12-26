"""One picture per feature of Z-Image-Turbo, through the HTTP routes, for a person to look at.

Text to picture, picture to picture, mask inpainting, ControlNet with a line drawing (and the same prompt without it),
a LoRA off and on with the same seed, and the refusal of a LoRA that does not exist. Writes PNGs and ``shots.json``
into ``--out``; exits 1 at the first request that does not answer as expected. Needs the GPU: run through gpuq.

    python scripts/research/pic_slice0_shots.py --model DIR --models-dir DIR --lora NAME --out DIR
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

SIZE = 1024
STEPS = 8
SEED = 11


def line_drawing(size: int = SIZE) -> bytes:
    """White lines on black: a house with a door, a round window and a tree."""
    im = Image.new("RGB", (size, size), "black")
    d = ImageDraw.Draw(im)
    u = size / 16
    for shape in (
        [(3, 8), (3, 14), (10, 14), (10, 8), (3, 8)],
        [(2, 8), (6.5, 3.5), (11, 8), (2, 8)],
        [(5, 14), (5, 10.5), (7, 10.5), (7, 14)],
        [(13, 14), (13, 10)],
    ):
        d.line([(x * u, y * u) for x, y in shape], fill="white", width=6)
    d.ellipse([7.8 * u, 9 * u, 9.2 * u, 10.4 * u], outline="white", width=6)
    d.ellipse([11.5 * u, 6 * u, 14.5 * u, 10 * u], outline="white", width=6)
    return png(im)


def hole_mask(size: int = SIZE) -> bytes:
    """Opaque but for a transparent ellipse in the lower right: that is the part an edit paints anew."""
    alpha = Image.new("L", (size, size), 255)
    ImageDraw.Draw(alpha).ellipse(
        [size * 0.58, size * 0.58, size * 0.92, size * 0.92], fill=0
    )
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    im.putalpha(alpha)
    return png(im)


def png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def kept_unchanged(before: bytes, after: bytes, mask: bytes) -> bool:
    """Whether every fully opaque pixel of ``mask`` is the same in both pictures."""
    a = Image.open(io.BytesIO(before)).convert("RGB")
    b = Image.open(io.BytesIO(after)).convert("RGB")
    keep = (
        Image.open(io.BytesIO(mask)).getchannel("A").point(lambda v: 255 * (v == 255))
    )
    diff = ImageChops.difference(a, b).convert("L").point(lambda v: 255 * (v > 1))
    return ImageChops.multiply(diff, keep).getbbox() is None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["YUNSHU_MODEL"] = args.model
    os.environ["YUNSHU_MODELS_DIR"] = args.models_dir
    os.environ.setdefault("YUNSHU_AUTH_DISABLED", "true")

    from fastapi.testclient import TestClient

    from yunshu_gateway.main import create_app

    log: list[dict] = []
    b64 = lambda raw: base64.b64encode(raw).decode()

    def ask(client, name, path, body, expect=200) -> bytes | None:
        t0 = time.monotonic()
        r = client.post(path, json=body)
        row = {
            "shot": name,
            "status": r.status_code,
            "s": round(time.monotonic() - t0, 2),
        }
        log.append(row)
        print(row, flush=True)
        if r.status_code != expect:
            print(r.text[:600], flush=True)
            raise SystemExit(1)
        if expect != 200:
            row["error"] = r.json()
            return None
        raw = base64.b64decode(r.json()["data"][0]["b64_json"])
        (out / f"{name}.png").write_bytes(raw)
        return raw

    fox = "a red fox sitting in fresh snow, winter forest, photograph"
    room = "a bright living room with a sofa by the window, photograph"
    common = {"size": f"{SIZE}x{SIZE}", "num_inference_steps": STEPS, "seed": SEED}
    with TestClient(create_app()) as client:
        base = ask(
            client, "1-text", "/v1/images/generations", {"prompt": fox, **common}
        )
        ask(
            client,
            "2-img2img",
            "/v1/images/edits",
            {
                "prompt": "a watercolor painting of a fox in snow",
                "image": b64(base),
                "denoise_strength": 0.7,
                **common,
            },
        )
        mask = hole_mask()
        (out / "3-mask-shape.png").write_bytes(mask)
        painted = ask(
            client,
            "3-mask",
            "/v1/images/edits",
            {
                "prompt": "a large blue ball lying in the snow, photograph",
                "image": b64(base),
                "mask": b64(mask),
                **common,
            },
        )
        same = kept_unchanged(base, painted, mask)
        log.append({"shot": "3-mask", "kept_pixels_unchanged": same})
        if not same:
            print("the kept area changed", flush=True)
            return 1
        lines = line_drawing()
        (out / "4-lines.png").write_bytes(lines)
        house = "a wooden cabin with a tree beside it, golden evening light, photograph"
        ask(
            client,
            "4-without-control",
            "/v1/images/generations",
            {"prompt": house, **common},
        )
        ask(
            client,
            "4-controlnet",
            "/v1/images/generations",
            {
                "prompt": house,
                "control_image": b64(lines),
                "control_scale": 0.9,
                **common,
            },
        )
        ask(client, "5-lora-off", "/v1/images/generations", {"prompt": room, **common})
        ask(
            client,
            "5-lora-on",
            "/v1/images/generations",
            {"prompt": f"{room} <lora:{args.lora}:1.0>", **common},
        )
        ask(
            client,
            "6-lora-missing",
            "/v1/images/generations",
            {"prompt": f"{room} <lora:no-such-adapter:1.0>", **common},
            expect=400,
        )
        ask(
            client,
            "7-after-error",
            "/v1/images/generations",
            {"prompt": room, **common},
        )
        ask(
            client,
            "8-2048",
            "/v1/images/generations",
            {
                "prompt": fox,
                "size": "2048x2048",
                "num_inference_steps": STEPS,
                "seed": SEED,
            },
        )
        t0 = time.monotonic()
        events = 0
        with client.stream(
            "POST",
            "/v1/images/generations/stream",
            json={
                "prompt": fox,
                "size": "1024x1024",
                "num_inference_steps": STEPS,
                "seed": SEED,
                "preview_interval": 2,
            },
        ) as r:
            # a preview is one SSE line of over 1 MiB, more than iter_lines takes
            text = "".join(r.iter_text())
            events = text.count("data: {")
            ended = text.rstrip().endswith("data: [DONE]")
        row = {
            "shot": "9-stream",
            "status": r.status_code,
            "events": events,
            "done": ended,
            "s": round(time.monotonic() - t0, 2),
        }
        log.append(row)
        print(row, flush=True)
    same = (out / "5-lora-off.png").read_bytes() == (
        out / "7-after-error.png"
    ).read_bytes()
    changed = (out / "5-lora-off.png").read_bytes() != (
        out / "5-lora-on.png"
    ).read_bytes()
    log.append({"lora_changes_the_picture": changed, "off_again_is_identical": same})
    (out / "shots.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print("RESULT", log[-1], flush=True)
    return 0 if same and changed else 1


if __name__ == "__main__":
    sys.exit(main())
