"""``modality`` modes for OCR and image generation."""

from __future__ import annotations

import base64
import hashlib
import io
import re

from ..spec import Cell
from . import Ctx, Fail, Outcome
from ._client import post_ok
from .modality_common import GREEN_PROMPT, RED_PROMPT


def _ocr(cell: Cell, ctx: Ctx) -> Outcome:
    from PIL import Image, ImageDraw, ImageFont

    lines = ["INVOICE 48213", "Total due: 1,275 EUR", "Pay before 2026-12-31"]
    img = Image.new("RGB", (900, 260), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 48)
    except OSError:
        font = ImageFont.load_default(size=48)
    for i, ln in enumerate(lines):
        draw.text((30, 20 + 75 * i), ln, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    r = post_ok(
        ctx,
        "/v1/ocr",
        data={"model": ctx.vars["model"]},
        files={"file": ("page.png", buf.getvalue(), "image/png")},
    )
    text = r.json().get("text", "")
    squashed = re.sub(r"[\s,]", "", text).lower()
    missing = [t for t in ("48213", "1275", "2026-12-31") if t not in squashed]
    if missing:
        raise Fail(f"the OCR text lacks {missing}: {text[:160]!r}")
    words = [
        w for ln in lines for w in re.findall(r"[\w-]+", ln.lower().replace(",", ""))
    ]
    heard = [w for w in words if w in re.sub(r"[,]", "", text.lower())]
    if len(heard) / len(words) < 0.8:
        raise Fail(
            f"only {len(heard)} of {len(words)} drawn words were read back: {text[:160]!r}"
        )
    usage = r.json().get("usage") or {}
    if usage.get("prompt_tokens", 1) <= 0:
        raise Fail(
            f"an image was read but usage.prompt_tokens is {usage.get('prompt_tokens')}"
        )
    return Outcome(
        evidence={"chars": len(text), "words_read": f"{len(heard)}/{len(words)}"}
    )


def _png_image(ctx: Ctx, prompt: str, size: str, steps: int, seed: int):
    """One generation through the route: the decoded RGB image of ``data[0].b64_json`` (a PNG, the requested size)."""
    import binascii

    from PIL import Image

    j = post_ok(
        ctx,
        "/v1/images/generations",
        json={
            "model": ctx.vars["model"],
            "prompt": prompt,
            "size": size,
            "num_inference_steps": steps,
            "seed": seed,
            "response_format": "b64_json",
        },
    ).json()
    rows = j.get("data") or []
    b64 = rows[0].get("b64_json") if rows and isinstance(rows[0], dict) else None
    if not b64:
        raise Fail(f"the answer has no data[0].b64_json: {str(j)[:160]}")
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise Fail(f"b64_json is not base64: {e}") from None
    try:
        im = Image.open(io.BytesIO(raw))
        fmt = im.format
        im.load()
    except Exception as e:  # noqa: BLE001 - any decode failure is the same verdict: not an image
        raise Fail(f"b64_json is not an image: {e}") from None
    if fmt != "PNG":
        raise Fail(f"the image is {fmt}, not PNG")
    return im.convert("RGB")


def _pixel_sha(im) -> str:
    """Digest of the decoded pixels (the PNG bytes are not the image: the same pixels always compare equal)."""
    return hashlib.sha256(im.tobytes()).hexdigest()


def _image(cell: Cell, ctx: Ctx) -> Outcome:
    """Image generation: a PNG of the requested size that is not blank, the same seed gives the same pixels, another
    seed gives other pixels, a bogus response_format is a 4xx, and (``contrast``) the prompt steers the colour."""
    from PIL import ImageStat

    size = str(cell.params.get("size", "512x512")).lower()
    w, h = (int(x) for x in size.split("x"))
    steps = int(cell.params.get("steps", 8))
    prompt = str(cell.params.get("prompt", "a vivid red apple on a white table"))
    min_var = float(cell.params.get("min_var", 100))
    seed = int(cell.params.get("seed", 7))
    bad: list[str] = []

    im = _png_image(ctx, prompt, size, steps, seed)
    if im.size != (w, h):
        raise Fail(f"asked for {w}x{h}, got {im.size[0]}x{im.size[1]}")
    variance = sum(ImageStat.Stat(im).var) / 3
    if variance <= min_var:
        raise Fail(
            f"the image is blank or flat (mean channel variance {variance:.1f} <= {min_var:g})"
        )
    digest = _pixel_sha(im)
    again = _pixel_sha(_png_image(ctx, prompt, size, steps, seed))
    if again != digest:
        bad.append(
            "the same seed gave different pixels (the seed does not make the output reproducible)"
        )
    other = _pixel_sha(_png_image(ctx, prompt, size, steps, seed + 1))
    if other == digest:
        bad.append(
            "another seed gave the same pixels (the seed does not reach the sampler)"
        )
    rb = ctx.client.post(
        "/v1/images/generations",
        json={"model": ctx.vars["model"], "prompt": "x", "response_format": "bogus"},
        timeout=600,
    )
    if not 400 <= rb.status_code < 500:
        bad.append(f"response_format=bogus -> {rb.status_code} (must be a 4xx)")
    evidence = {
        "size": size,
        "steps": steps,
        "variance": round(variance, 1),
        "sha": digest[:12],
    }
    if cell.params.get("contrast"):
        pair = {}
        for name, prompt in (("red", RED_PROMPT), ("green", GREEN_PROMPT)):
            img = _png_image(ctx, prompt, size, steps, seed)
            if img.size != (w, h):
                bad.append(
                    f"the {name} prompt's image is {img.size[0]}x{img.size[1]}, not {w}x{h}"
                )
            var = sum(ImageStat.Stat(img).var) / 3
            if var <= min_var:
                bad.append(
                    f"the {name} prompt's image is blank or flat (variance {var:.1f})"
                )
            pair[name] = ImageStat.Stat(img).mean
        red, green = pair["red"], pair["green"]
        if not (red[0] - red[1]) > (green[0] - green[1]):
            bad.append(
                f"the red prompt is not redder than the green prompt (R-G {red[0] - red[1]:+.0f} vs {green[0] - green[1]:+.0f})"
            )
        if not (green[1] - green[0]) > (red[1] - red[0]):
            bad.append(
                f"the green prompt is not greener than the red prompt (G-R {green[1] - green[0]:+.0f} vs {red[1] - red[0]:+.0f})"
            )
        evidence["rgb_red_prompt"] = [round(x) for x in red]
        evidence["rgb_green_prompt"] = [round(x) for x in green]
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(evidence=evidence)
