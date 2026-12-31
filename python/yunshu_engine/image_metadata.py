"""The recipe inside a picture: what it was made with, written into the file itself.

Off unless a request or ``YUNSHU_IMAGE_METADATA`` asks for it. A prompt inside a picture somebody shares is told to
everybody who opens that file, so the person sharing it is the one who has to want it (frontend/docs/guides/pictures.mdx).

The form is the one the picture tools already read:

* a PNG ``parameters`` text chunk — the line AUTOMATIC1111's webui writes and every viewer of generated pictures
  shows (sd-webui's own PNG Info, ComfyUI, Civitai);
* the exact recipe as JSON in a ``yunshu:recipe`` chunk next to it, because the ``parameters`` line is read by
  splitting on commas and a prompt with a comma in it does not survive that;
* for jpeg and webp, which have no text chunk, the same JSON in EXIF UserComment: mflux's tag (0x9286) with
  mflux's ``ASCII\\0\\0\\0`` codeset prefix and mflux's key names, so a picture made here reads back in mflux's
  tools and one made there reads here (``read``).

mflux's own ``MetadataBuilder`` is not called for the PNG side: its XMP packet and its IPTC records name MFLUX as
the creator, the credit and the by-line, which is not a claim this server makes. The EXIF side of it is the part
other tools read, and that is reused as it stands.

Nothing here is on a route: ``read`` is a function and its test, so a person can ask what a picture they were sent
was made with; no endpoint exposes it yet.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

PARAMETERS_CHUNK = "parameters"
RECIPE_CHUNK = "yunshu:recipe"
#: EXIF UserComment, the tag mflux writes its own recipe into
USER_COMMENT_TAG = 0x9286
_USER_COMMENT_PREFIX = b"ASCII\x00\x00\x00"


def recipe_of(
    *,
    prompt: str,
    negative_prompt: str | None = None,
    seed: int,
    steps: int,
    guidance: float | None = None,
    width: int,
    height: int,
    model: str,
    loras: list[tuple[str, float]] | None = None,
) -> dict[str, Any]:
    """What one picture was made with, under the key names mflux writes for the same things.

    A LoRA is named by its file name, not its path: the recipe travels inside a picture that gets shared, and the
    directory a model lives in is not part of what the picture was made with."""
    named = [(str(Path(path).name), float(weight)) for path, weight in (loras or [])]
    return {
        "prompt": prompt,
        "negative_prompt": negative_prompt or None,
        "seed": int(seed),
        "steps": int(steps),
        "guidance": float(guidance) if guidance else None,
        "width": int(width),
        "height": int(height),
        "model": model,
        "lora_paths": [name for name, _ in named] or None,
        "lora_scales": [weight for _, weight in named] or None,
    }


def parameters_line(recipe: dict[str, Any]) -> str:
    """The recipe as the one line picture viewers show, in AUTOMATIC1111's shape."""
    parts = [f"Steps: {recipe['steps']}"]
    if recipe.get("guidance"):
        parts.append(f"CFG scale: {recipe['guidance']:g}")
    parts += [f"Seed: {recipe['seed']}", f"Size: {recipe['width']}x{recipe['height']}"]
    if recipe.get("model"):
        parts.append(f"Model: {recipe['model']}")
    loras = recipe.get("lora_paths") or []
    if loras:
        scales = recipe.get("lora_scales") or []
        named = [
            f"{name}: {scales[i]:g}" if i < len(scales) else name
            for i, name in enumerate(loras)
        ]
        parts.append("LoRA: " + ", ".join(named))
    line = str(recipe.get("prompt") or "")
    if recipe.get("negative_prompt"):
        line += f"\nNegative prompt: {recipe['negative_prompt']}"
    return f"{line}\n{', '.join(parts)}"


def png_info(recipe: dict[str, Any] | None) -> Any:
    """The PNG text chunks a recipe is written as, or None when there is no recipe (the default: the picture is saved
    exactly as before, in one pass and no re-encode)."""
    if not recipe:
        return None
    from PIL import PngImagePlugin

    info = PngImagePlugin.PngInfo()
    info.add_text(PARAMETERS_CHUNK, parameters_line(recipe))
    info.add_text(RECIPE_CHUNK, json.dumps(recipe, ensure_ascii=False))
    return info


def read(data: bytes) -> dict[str, Any] | None:
    """What a picture was made with, out of the file itself: the JSON chunk of a PNG, else EXIF UserComment (jpeg,
    webp — and a picture mflux wrote). None when the file carries no recipe or is not a picture."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as image:
            chunk = (getattr(image, "text", None) or {}).get(RECIPE_CHUNK)
            if chunk:
                recipe = json.loads(chunk)
            else:
                comment = image.getexif().get(USER_COMMENT_TAG)
                if not comment:
                    return None
                recipe = json.loads(_strip_prefix(bytes(comment)))
    except (UnidentifiedImageError, OSError, ValueError, json.JSONDecodeError):
        return None
    return recipe if isinstance(recipe, dict) else None


def exif(data: bytes) -> bytes | None:
    """EXIF bytes carrying the recipe, for a format with no PNG text chunk (jpeg, webp). None when the picture has no
    recipe: the conversion then writes the file it was asked for and nothing else."""
    recipe = read(data)
    if recipe is None:
        return None
    from PIL import Image

    exif = Image.Exif()
    exif[USER_COMMENT_TAG] = _user_comment(recipe)
    blob: bytes = exif.tobytes()  # PIL's stub says Any
    return blob


def _user_comment(recipe: dict[str, Any]) -> bytes:
    """The JSON under EXIF's codeset prefix, the shape mflux writes."""
    return _USER_COMMENT_PREFIX + json.dumps(recipe, ensure_ascii=False).encode("utf-8")


def _strip_prefix(comment: bytes) -> bytes:
    """The JSON of a UserComment without its codeset prefix (``ASCII\\0\\0\\0``; a picture from elsewhere may carry
    another codeset, or none)."""
    body = comment
    for prefix in (_USER_COMMENT_PREFIX, b"UTF8\x00\x00\x00", b"UNICODE\x00"):
        if body.startswith(prefix):
            body = body[len(prefix) :]
            break
    return body.strip(b"\x00").strip()
