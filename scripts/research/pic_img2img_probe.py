"""The same source through picture-to-picture at several strengths and with a seed other than the source's.

Answers whether a style prompt takes effect: ``--source`` is a picture made with seed 11.

    python scripts/research/pic_img2img_probe.py --model DIR --models-dir DIR --source PNG --out DIR
"""

from __future__ import annotations

import argparse
import base64
import os
import sys
from pathlib import Path

PROMPT = "a watercolor painting of a fox in snow"
#: (name, seed, denoise_strength); strength None is text to picture, the control that the model paints the style
SHOTS = [
    ("2e-text-only-other-seed", 99, None),
    ("2f-img2img-1.0-other-seed", 99, 1.0),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for flag in ("--model", "--models-dir", "--source", "--out"):
        ap.add_argument(flag, required=True)
    args = ap.parse_args(argv)
    os.environ["YUNSHU_MODEL"] = args.model
    os.environ["YUNSHU_MODELS_DIR"] = args.models_dir
    os.environ.setdefault("YUNSHU_AUTH_DISABLED", "true")

    from fastapi.testclient import TestClient

    from yunshu_gateway.main import create_app

    source = base64.b64encode(Path(args.source).read_bytes()).decode()
    with TestClient(create_app()) as client:
        for name, seed, strength in SHOTS:
            body = {
                "model": Path(args.model).name,
                "prompt": PROMPT,
                "seed": seed,
                "size": "1024x1024",
                "num_inference_steps": 8,
            }
            if strength is None:
                r = client.post("/v1/images/generations", json=body)
            else:
                body |= {"image": source, "denoise_strength": strength}
                r = client.post("/v1/images/edits", json=body)
            print({"shot": name, "status": r.status_code}, flush=True)
            if r.status_code != 200:
                print(r.text[:400])
                return 1
            raw = base64.b64decode(r.json()["data"][0]["b64_json"])
            (Path(args.out) / f"{name}.png").write_bytes(raw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
