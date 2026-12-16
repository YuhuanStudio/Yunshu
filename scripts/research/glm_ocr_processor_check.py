"""GLM-OCR through the chat load path: the processor has an image processor and an image request yields pixel_values.

usage: python scripts/research/glm_ocr_processor_check.py /path/to/GLM-OCR-bf16
Prints PASS/FAIL. 12-16: before the fix the chat load got a tokenizer-only backend (image_processor None).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


def main() -> int:
    model = Path(os.path.expandvars(sys.argv[1]))
    from mlx_vlm.utils import load_processor, prepare_inputs
    from PIL import Image, ImageDraw

    from yunshu_engine.engine_load import _import_family_processing

    _import_family_processing("glm_ocr")
    proc = load_processor(model)
    ip = getattr(proc, "image_processor", None)
    print(
        "processor:",
        type(proc).__name__,
        "image_processor:",
        type(ip).__name__ if ip else None,
    )
    img = Image.new("RGB", (448, 112), "white")
    ImageDraw.Draw(img).text((10, 40), "Yunshu 12345", fill="black")
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "t.png")
        img.save(path)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Text Recognition:"},
                ],
            }
        ]
        prompt = proc.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        raw = prepare_inputs(
            proc, images=[path], prompts=prompt, add_special_tokens=True
        )
    pv = raw.get("pixel_values")
    print("pixel_values:", None if pv is None else tuple(pv.shape))
    ok = ip is not None and pv is not None
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
