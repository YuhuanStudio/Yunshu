"""One picture per feature of Qwen-Image-2.1 (or its Turbo), through the HTTP routes, for a person to look at.

Base: text to picture, picture to picture, mask inpainting, a negative prompt with guidance (and the same prompt
without), ControlNet with a line drawing (and without), a LoRA off and on with the same seed. Turbo: text, mask, LoRA.
Also records how long each picture took and the largest MLX memory so far. Writes PNGs and ``shots.json`` into
``--out``; exits 1 at the first request that does not answer as expected. Needs the GPU: run through gpuq.

    python scripts/research/pic_slice1_shots.py --model DIR --models-dir DIR --lora NAME --out DIR [--turbo]
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

from pic_slice0_shots import hole_mask, kept_unchanged, line_drawing

SIZE = 768
STEPS = 30
TURBO_STEPS = 8
SEED = 11

FOX = "a red fox sitting in fresh snow, winter forest, photograph"
#: the same words for off and on; "Anime, 二次元" are the LoRA's trigger words
ROOM = "Anime, 二次元: a bright living room with a sofa by the window"
HOUSE = "a wooden cabin with a tree beside it, golden evening light, photograph"


def plan(turbo: bool, lora: str) -> list[dict]:
    """The requests, in order. ``source`` names an earlier shot whose picture is sent as ``image``."""
    edit, gen = "/v1/images/edits", "/v1/images/generations"
    shots = [
        {"name": "1-text", "path": gen, "body": {"prompt": FOX}},
        {
            "name": "3-mask",
            "path": edit,
            "source": "1-text",
            "mask": True,
            "body": {
                "prompt": "Add a large blue ball lying in the snow beside the fox"
            },
        },
        {"name": "5-lora-off", "path": gen, "body": {"prompt": ROOM}},
        {
            "name": "5-lora-on",
            "path": gen,
            "body": {"prompt": f"{ROOM} <lora:{lora}:1.0>"},
        },
        {"name": "7-lora-off-again", "path": gen, "body": {"prompt": ROOM}},
    ]
    if turbo:
        shots.append(
            {
                "name": "8-turbo-refuses-negative",
                "path": gen,
                "body": {"prompt": FOX, "negative_prompt": "blurry"},
                "expect": 400,
            }
        )
        return shots
    shots += [
        {
            "name": "2-img2img",
            "path": edit,
            "source": "1-text",
            "body": {
                "prompt": "a watercolor painting of the fox in snow",
                "denoise_strength": 0.7,
            },
        },
        {
            "name": "6-without-negative",
            "path": gen,
            "body": {"prompt": HOUSE, "guidance_scale": 4.0},
        },
        {
            "name": "6-negative",
            "path": gen,
            "body": {
                "prompt": HOUSE,
                "guidance_scale": 4.0,
                "negative_prompt": "tree, leaves",
            },
        },
        {
            "name": "4-controlnet",
            "path": gen,
            "lines": True,
            "body": {"prompt": HOUSE, "control_scale": 0.9},
        },
    ]
    return shots


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--turbo", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["YUNSHU_MODEL"] = args.model
    os.environ["YUNSHU_MODELS_DIR"] = args.models_dir
    os.environ.setdefault("YUNSHU_AUTH_DISABLED", "true")

    import mlx.core as mx
    from fastapi.testclient import TestClient

    from yunshu_gateway.main import create_app

    b64 = lambda raw: base64.b64encode(raw).decode()  # noqa: E731
    pictures: dict[str, bytes] = {}
    log: list[dict] = []
    name = Path(args.model).name
    with TestClient(create_app()) as client:
        for shot in plan(args.turbo, args.lora):
            body = dict(shot["body"], model=name, seed=SEED, size=f"{SIZE}x{SIZE}")
            body["num_inference_steps"] = TURBO_STEPS if args.turbo else STEPS
            if "source" in shot:
                body["image"] = b64(pictures[shot["source"]])
            mask = hole_mask(SIZE) if shot.get("mask") else None
            if mask:
                body["mask"] = b64(mask)
            if shot.get("lines"):
                lines = line_drawing(SIZE)
                (out / "4-lines.png").write_bytes(lines)
                body["control_image"] = b64(lines)
            expect = shot.get("expect", 200)
            t0 = time.monotonic()
            r = client.post(shot["path"], json=body)
            row = {
                "shot": shot["name"],
                "status": r.status_code,
                "s": round(time.monotonic() - t0, 2),
                "peak_gb": round(mx.get_peak_memory() / 2**30, 1),
                "active_gb": round(mx.get_active_memory() / 2**30, 1),
                "cache_gb": round(mx.get_cache_memory() / 2**30, 1),
            }
            log.append(row)
            print(row, flush=True)
            (out / "shots.json").write_text(json.dumps(log, indent=1))
            if r.status_code != expect:
                print(r.text[:600], flush=True)
                return 1
            if expect != 200:
                row["error"] = r.json()
                continue
            raw = base64.b64decode(r.json()["data"][0]["b64_json"])
            pictures[shot["name"]] = raw
            (out / f"{shot['name']}.png").write_bytes(raw)
            if mask and not kept_unchanged(pictures[shot["source"]], raw, mask):
                print("the kept area changed", flush=True)
                return 1
    changed = pictures["5-lora-off"] != pictures["5-lora-on"]
    same = pictures["5-lora-off"] == pictures["7-lora-off-again"]
    log.append({"lora_changes_the_picture": changed, "off_again_is_identical": same})
    (out / "shots.json").write_text(json.dumps(log, indent=1))
    print("RESULT", log[-1], flush=True)
    return 0 if same and changed else 1


if __name__ == "__main__":
    sys.exit(main())
