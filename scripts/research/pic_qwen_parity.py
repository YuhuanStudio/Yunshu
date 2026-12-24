"""Is a Qwen-Image-2.1 picture through Yunshu's routes the picture mflux's own call makes?

Same prompt, seed, size, steps and settings through both: plain text to picture, a LoRA, a mask, a negative prompt with
guidance, and the ControlNet. ``--arm yunshu`` and ``--arm mflux`` each write ``<out>/<arm>/<case>.png``; ``--arm
compare`` (no model, no GPU) prints per case how far the two are apart and exits 1 unless every pixel is within
``TOLERANCE``. The two model arms need the GPU: run through gpuq.

    python scripts/research/pic_qwen_parity.py --arm ARM --out DIR [--model DIR --models-dir DIR --source PNG
        --lora FILE --controlnet FILE]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageChops

from pic_slice0_shots import hole_mask, line_drawing

SIZE = 768
STEPS = 20
SEED = 11
TOLERANCE = 0  # largest difference of one channel of one pixel, of 255

ROOM = "a bright living room with a sofa by the window, photograph"
HOUSE = "a wooden cabin with a tree beside it, golden evening light, photograph"
#: case -> what it sets beyond the prompt
CASES: dict[str, dict] = {
    "text": {"prompt": ROOM},
    "lora": {"prompt": ROOM, "lora": 1.0},
    "mask": {"prompt": "Add a large blue ball lying in the snow", "mask": True},
    "negative": {"prompt": HOUSE, "guidance": 4.0, "negative": "tree, leaves"},
    "control": {"prompt": HOUSE, "control": 0.9},
}


def difference(a: Path, b: Path) -> dict:
    """Largest and mean difference per channel of two pictures of one size."""
    x, y = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    if x.size != y.size:
        return {"max": 255, "mean": 255.0, "sizes": [x.size, y.size]}
    hist = ImageChops.difference(x, y).histogram()
    total = x.size[0] * x.size[1] * 3
    return {
        "max": max(v % 256 for v, n in enumerate(hist) if n),
        "mean": round(sum((v % 256) * n for v, n in enumerate(hist)) / total, 4),
    }


def compare(out: Path) -> int:
    rows = {
        case: difference(out / "yunshu" / f"{case}.png", out / "mflux" / f"{case}.png")
        for case in CASES
    }
    # a setting that changes nothing would agree for free
    text = out / "yunshu" / "text.png"
    rows["lora"]["changes_the_picture"] = (
        difference(text, out / "yunshu" / "lora.png")["max"] > 0
    )
    (out / "parity.json").write_text(json.dumps(rows, indent=1))
    print("RESULT", rows, flush=True)
    return 0 if all(r["max"] <= TOLERANCE for r in rows.values()) else 1


def run_yunshu(args, out: Path) -> None:
    os.environ["YUNSHU_MODEL"] = args.model
    os.environ["YUNSHU_MODELS_DIR"] = args.models_dir
    os.environ.setdefault("YUNSHU_AUTH_DISABLED", "true")

    from fastapi.testclient import TestClient

    from yunshu_gateway.main import create_app

    b64 = lambda raw: base64.b64encode(raw).decode()  # noqa: E731
    lora = Path(args.lora).stem
    with TestClient(create_app()) as client:
        for case, spec in CASES.items():
            body = {
                "model": Path(args.model).name,
                "prompt": spec["prompt"],
                "seed": SEED,
                "size": f"{SIZE}x{SIZE}",
                "num_inference_steps": STEPS,
            }
            path = "/v1/images/generations"
            if "lora" in spec:
                body["prompt"] += f" <lora:{lora}:{spec['lora']}>"
            if "mask" in spec:
                path = "/v1/images/edits"
                body["image"] = b64(Path(args.source).read_bytes())
                body["mask"] = b64(hole_mask(SIZE))
            if "guidance" in spec:
                body["guidance_scale"] = spec["guidance"]
                body["negative_prompt"] = spec["negative"]
            if "control" in spec:
                body["control_image"] = b64(line_drawing(SIZE))
                body["control_scale"] = spec["control"]
            r = client.post(path, json=body)
            print({"case": case, "status": r.status_code}, flush=True)
            if r.status_code != 200:
                raise SystemExit(r.text[:400])
            (out / f"{case}.png").write_bytes(
                base64.b64decode(r.json()["data"][0]["b64_json"])
            )


def run_mflux(args, out: Path) -> None:
    import mlx.core as mx
    from mflux.models.common.config import ModelConfig
    from mflux.models.qwen21.variants.controlnet.qwen_image_21_controlnet import (
        QwenImage21Controlnet,
    )
    from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

    from yunshu_engine.qwen21_image_engine import encode_png, mask_from_alpha

    mx.set_cache_limit(2 << 30)

    def save(case, generated):
        (out / f"{case}.png").write_bytes(
            encode_png(generated.image, transparent=False)
        )
        print({"case": case}, flush=True)
        mx.clear_cache()

    def call(spec, **extra):
        return {
            "seed": SEED,
            "prompt": spec["prompt"],
            "num_inference_steps": STEPS,
            "height": SIZE,
            "width": SIZE,
            **extra,
        }

    for lora in (False, True):
        model = QwenImage21Edit(
            model_path=args.model,
            model_config=ModelConfig.qwen_image_21(),
            **(
                {"lora_paths": [args.lora], "lora_scales": [1.0], "bake_lora": False}
                if lora
                else {}
            ),
        )
        for case, spec in CASES.items():
            if "control" in spec or ("lora" in spec) != lora:
                continue
            extra: dict = {}
            if "mask" in spec:
                extra = {
                    "image_paths": [Path(args.source)],
                    "mask_image": mask_from_alpha(hole_mask(SIZE)),
                    "strength": 1.0,
                }
            if "guidance" in spec:
                extra = {
                    "guidance": spec["guidance"],
                    "negative_prompt": spec["negative"],
                }
            save(case, model.generate_image(**call(spec, **extra)))
        del model
        mx.clear_cache()
    lines = Image.open(io.BytesIO(line_drawing(SIZE))).convert("RGBA")
    model = QwenImage21Controlnet(
        model_path=args.model,
        model_config=ModelConfig.qwen_image_21_controlnet_union(),
        controlnet_path=args.controlnet,
    )
    spec = CASES["control"]
    save(
        "control",
        model.generate_image(
            **call(
                spec, controlnet_image_path=lines, controlnet_strength=spec["control"]
            )
        ),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("yunshu", "mflux", "compare"), required=True)
    ap.add_argument("--out", required=True)
    for flag in ("--model", "--models-dir", "--source", "--lora", "--controlnet"):
        ap.add_argument(flag)
    args = ap.parse_args(argv)
    root = Path(args.out)
    if args.arm == "compare":
        return compare(root)
    out = root / args.arm
    out.mkdir(parents=True, exist_ok=True)
    (run_yunshu if args.arm == "yunshu" else run_mflux)(args, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
