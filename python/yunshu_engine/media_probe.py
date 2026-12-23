"""Does a model's prompt state in front of a medium depend on what comes after it? (SPEC-90, B-491)

The prefix cache may key each medium at its own position (``media_keys``) only if the state of the tokens before it is
the same whatever follows. That is a property of the model and its processor, so it is measured, not declared: two
prompts with the same head and a different later image go through the processor and ``get_input_embeddings`` as a real
request does, and everything the head positions get must be equal. Decoder layers are causal; the one way around that
is what these inputs carry (a mask row that attends forward, cross-attention states). What the probe does not know how
to compare is a refusal, and so is an error.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

logger = logging.getLogger(__name__)

# what a probe that found nothing returns (head positions get the same inputs); else the failing property
passed = ""


# inputs with one row per medium (the first medium's row must not depend on the others)
PER_MEDIUM = (
    "image_grid_thw",
    "video_grid_thw",
    "image_sizes",
    "image_position_ids",
    "video_position_ids",
    "pixel_attention_mask",
    "spatial_shapes",
)
# what an audio encoder reads; the state it becomes is in ``inputs_embeds``, compared position by position. These are
# padded to the longest clip of the prompt, so their own rows cannot be compared between two prompts.
ENCODER_INPUTS = ("input_features", "input_features_mask", "feature_attention_mask")
# inputs with one row per prompt position
PER_POSITION = (
    "inputs_embeds",
    "per_layer_inputs",
    "visual_pos_masks",
    "mm_token_type_ids",
    "token_type_ids",
    "attention_mask",
)


def compare_head(a: dict, b: dict, head: int, tokens: int) -> str:
    """The first input in which the ``head`` positions of two prompts' features differ (``a``: of ``tokens``
    positions), or ``passed``. An input this does not know is named too."""
    import mlx.core as mx

    def differ(x: Any, y: Any) -> bool:
        if x.shape != y.shape:
            return True
        if x.dtype == mx.bool_:
            return not bool(mx.array_equal(x, y).item())
        # relative to the values, and no finer than their type: the same tower in a batch of one or two images differs
        # by a few units in the last place (bfloat16: 0.6% of the largest value on the tiny checkpoints)
        slack = {mx.bfloat16: 4 * 2**-7, mx.float16: 4 * 2**-10}.get(x.dtype, 1e-3)
        x, y = x.astype(mx.float32), y.astype(mx.float32)
        scale = mx.maximum(mx.abs(x).max(), 1e-9)
        return bool((mx.abs(x - y).max() > slack * scale).item())

    for name in sorted(set(a) | set(b)):
        x, y = a.get(name), b.get(name)
        if name == "rope_deltas" or name in ENCODER_INPUTS:
            continue  # the decode offset, per request; an encoder's own input
        if x is None and y is None:
            continue
        if x is None or y is None:
            return f"{name} only in one prompt"
        if name == "deepstack_visual_embeds":
            return "DeepStack features (restore not yet shown equal to a cold run)"
        if "cross_attention" in name:
            return "cross-attention states reach every later token"
        if not isinstance(x, mx.array) or not isinstance(y, mx.array):
            return f"unknown input {name}"
        if name in ("attention_mask_4d", "attention_mask") and x.ndim == 4:
            if differ(x[..., :head, :head], y[..., :head, :head]):
                return "attention mask"
            later = x[..., :head, head:]
            if later.size and bool(
                (later if x.dtype == mx.bool_ else later > -1e8).any().item()
            ):
                return "the head attends to later tokens"
        elif name == "position_ids" and x.ndim in (2, 3) and x.shape[-1] == tokens:
            if differ(x[..., :head], y[..., :head]):
                return "positions"
        elif name in PER_MEDIUM and x.ndim >= 1:
            if differ(x[:1], y[:1]):
                return str(name)
        elif name in PER_POSITION and x.ndim >= 2 and x.shape[1] == tokens:
            if differ(x[:, :head], y[:, :head]):
                return "embeddings" if name == "inputs_embeds" else str(name)
        else:
            return f"unknown input {name}"
    return passed


def pictures(folder: str) -> list[str]:
    """Three pictures with content, of different shapes."""
    from pathlib import Path

    import numpy as np
    from PIL import Image

    paths = []
    for i, (w, h) in enumerate(((224, 224), (448, 224), (224, 448))):
        y, x = np.mgrid[0:h, 0:w]
        rgb = np.stack(
            [(x * (i + 1)) % 256, (y * (i + 2)) % 256, ((x + y) // (i + 1)) % 256],
            axis=-1,
        ).astype(np.uint8)
        rgb[h // 4 : h // 2, w // 4 : w // 2] = (250, 20 * i, 30)
        path = Path(folder) / f"{i}.png"
        Image.fromarray(rgb).save(path)
        paths.append(str(path))
    return paths


def sounds(folder: str) -> list:
    """Three 16 kHz clips with content, of different lengths: a later, longer clip changes the padding of the first."""
    import numpy as np

    clips = []
    for i, seconds in enumerate((1.0, 2.0, 3.5)):
        t = np.arange(int(16000 * seconds), dtype=np.float32) / 16000
        clips.append(
            (0.3 * np.sin(2 * np.pi * (220 + 170 * i) * t * (1 + t))).astype(np.float32)
        )
    return clips


def probe(
    run: Callable[[list], tuple[list[int], dict]],
    make_images: Callable[[str], Sequence[Any]],
    media: set[int],
) -> tuple[str, float]:
    """``(failed property or passed, seconds)``. ``run(images)`` prepares one prompt holding those images in order and
    returns its token ids and features; ``make_images(folder)``: three pictures of different shapes. Compared: the
    state in front of a later image when that image changes, and the state of one image when another joins it."""
    import shutil
    import tempfile

    start = time.perf_counter()
    folder = None
    try:
        folder = tempfile.mkdtemp(prefix="yunshu-media-probe-")
        first, second, other = make_images(folder)
        ids_a, a = run([first, second])
        ids_b, b = run([first, other])
        ids_one, one = run([first])
        runs = [i for i, t in enumerate(ids_a) if t in media]
        if not runs:
            raise ValueError("no media placeholders in the probe prompt")
        head = runs[0]
        while head + 1 < len(ids_a) and ids_a[head + 1] in media:
            head += 1
        later = next((i for i in runs if i > head), None)
        if later is None:
            raise ValueError("the two probe images share one placeholder run")
        if ids_a[:later] != ids_b[:later] or ids_a[: head + 1] != ids_one[: head + 1]:
            return "token ids", time.perf_counter() - start
        failed = compare_head(a, b, later, len(ids_a)) or compare_head(
            one, _cut(a, head + 1, len(ids_a), len(ids_one)), head + 1, len(ids_one)
        )
    except Exception as exc:  # noqa: BLE001 - fail closed: what cannot be probed is not keyed by span
        logger.warning("media prefix probe failed", exc_info=True)
        failed = f"probe error: {type(exc).__name__}"
    finally:
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
    return failed, time.perf_counter() - start


def _cut(features: dict, head: int, tokens: int, length: int) -> dict:
    """``features`` of a ``tokens``-position prompt cut to ``length`` positions, so that the one-image prompt and the
    two-image one compare position by position (``head`` of them are looked at)."""
    out = {}
    for name, x in features.items():
        shape: tuple[int, ...] = getattr(x, "shape", ())
        if name in PER_MEDIUM:
            out[name] = x
        elif len(shape) == 4 and shape[-1] == tokens:
            out[name] = x[..., :length, :length]
        elif name == "position_ids" and shape and shape[-1] == tokens:
            out[name] = x[..., :length]
        elif len(shape) >= 2 and shape[1] == tokens:
            out[name] = x[:, :length]
        else:
            out[name] = x
    return out
