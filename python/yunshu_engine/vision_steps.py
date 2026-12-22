# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/glm_ocr/vision.py (v0.6.x)  VisionModel.__call__
"""The GLM-OCR vision tower as a generator: one engine task per slice of transformer blocks.

``prepare_media`` encodes an image lazily and the first prompt step evaluates the whole vision tower in one task
(456 ms for a 1080p screenshot, 10 k patches; SPEC-34 trace), which holds the MLX thread and stalls every other
engine's decode. The tower is a plain stack of blocks, so ``glm_ocr_vision_steps`` runs the same code block by block
with an evaluation after each (an evaluation boundary does not change the arithmetic) and yields every ``slice_s``
seconds. The result is what ``VisionModel.__call__`` returns; ``get_input_embeddings`` takes it as
``cached_image_features``.
"""

from __future__ import annotations

import time
from collections.abc import Generator
from typing import Any


def supported(model: Any) -> bool:
    """True for a model whose vision tower is mlx-vlm's GLM-OCR ``VisionModel`` (the code reproduced here)."""
    vt = getattr(model, "vision_tower", None)
    return (
        vt is not None
        and type(vt).__module__.endswith("glm_ocr.vision")
        and hasattr(vt, "blocks")
        and hasattr(vt, "downsample")
    )


def warm(model: Any, processor: Any) -> bool:
    """Compile the vision tower's kernels at load time on a small image (upstream splash 38cb725a's
    ``preparePipelines``, SPEC-46 L115): the first real image then finds every kernel compiled
    instead of paying the pipeline-creation stall (upstream measured 60-130 ms on Qwen4 vision;
    the stepped path, SPEC-34, slices the tower's WORK but the first image still pays its
    COMPILATION). Runs the same calls as ``glm_ocr_vision_steps`` — patch_embed, rot_pos_emb,
    every block, post_layernorm, downsample, merger — unsliced and evaluated, so every kernel
    family dispatches once. The image size is the one proven to yield pixel_values on the real
    checkpoint (scripts/research/glm_ocr_processor_check.py: 448x112 -> (256, 1176)); a processor
    that yields no pixel_values returns False (nothing warmable). The caller treats any failure
    as a log line, never a load breaker."""
    if not supported(model):
        return False
    import mlx.core as mx
    from mlx_vlm.utils import prepare_inputs
    from PIL import Image

    vt = model.vision_tower
    raw = prepare_inputs(
        processor,
        images=[Image.new("RGB", (448, 112), (255, 255, 255))],
        prompts="",
        image_token_index=getattr(model.config, "image_token_index", None),
        add_special_tokens=True,
    )
    if raw.get("pixel_values") is None:
        return False
    pixel_values = raw["pixel_values"].astype(vt.patch_embed.proj.weight.dtype)
    grid_thw = raw["image_grid_thw"]
    hidden_states = vt.patch_embed(pixel_values)
    position_embeddings, _ = vt.rot_pos_emb(grid_thw)
    seq_lens = grid_thw[:, 1] * grid_thw[:, 2]
    repeats = grid_thw[:, 0]
    repeated_values: list[int] = []
    for seq_len, repeat_count in zip(seq_lens.tolist(), repeats.tolist(), strict=True):
        repeated_values.extend([seq_len] * repeat_count)
    cu_seqlens = mx.array(repeated_values).cumsum(axis=0)
    cu_seqlens = mx.pad(cu_seqlens, (1, 0), constant_values=0)
    mx.eval(hidden_states, position_embeddings, cu_seqlens)
    for blk in vt.blocks:
        hidden_states = blk(
            hidden_states,
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
        )
        mx.eval(hidden_states)
    hidden_states = vt.post_layernorm(hidden_states)
    hidden_states = hidden_states.reshape(
        -1, vt.spatial_merge_size, vt.spatial_merge_size, hidden_states.shape[-1]
    )
    hidden_states = vt.downsample(hidden_states).reshape(-1, vt.config.out_hidden_size)
    out = vt.merger(hidden_states)
    mx.eval(out)
    return True


def glm_ocr_vision_steps(
    vt: Any, pixel_values: Any, grid_thw: Any, *, slice_s: float
) -> Generator[None, None, Any]:
    """``vt(pixel_values, grid_thw)`` evaluated in slices; returns the merged image features (evaluated)."""
    import mlx.core as mx

    hidden_states = vt.patch_embed(pixel_values)
    position_embeddings, _ = vt.rot_pos_emb(grid_thw)
    seq_lens = grid_thw[:, 1] * grid_thw[:, 2]
    repeats = grid_thw[:, 0]
    repeated_values: list[int] = []
    for seq_len, repeat_count in zip(seq_lens.tolist(), repeats.tolist(), strict=True):
        repeated_values.extend([seq_len] * repeat_count)
    cu_seqlens = mx.array(repeated_values).cumsum(axis=0)
    cu_seqlens = mx.pad(cu_seqlens, (1, 0), constant_values=0)
    mx.eval(hidden_states, position_embeddings, cu_seqlens)
    yield
    last = time.perf_counter()
    for blk in vt.blocks:
        hidden_states = blk(
            hidden_states,
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
        )
        mx.eval(hidden_states)
        if time.perf_counter() - last >= slice_s:
            yield
            last = time.perf_counter()
    hidden_states = vt.post_layernorm(hidden_states)
    hidden_states = hidden_states.reshape(
        -1, vt.spatial_merge_size, vt.spatial_merge_size, hidden_states.shape[-1]
    )
    hidden_states = vt.downsample(hidden_states).reshape(-1, vt.config.out_hidden_size)
    out = vt.merger(hidden_states)
    mx.eval(out)
    return out


def tower_supported(model: Any) -> bool:
    """True for a model whose vision tower ``image_tower_steps`` reproduces (patch embedding, interpolated positions,
    rotary blocks, merger) and that has no deepstack features. That each image then encodes on its own is the
    family's declaration (``Traits.media_span_keys``)."""
    vt = getattr(model, "vision_tower", None)
    if vt is None or getattr(vt, "deepstack_visual_indexes", None):
        return False
    return all(
        hasattr(vt, name)
        for name in (
            "patch_embed",
            "fast_pos_embed_interpolate",
            "rot_pos_emb",
            "blocks",
            "merger",
        )
    )


def image_tower_steps(
    vt: Any, pixel_values: Any, grid_thw: Any, *, slice_s: float
) -> Generator[None, None, Any]:
    """``vt(pixel_values, grid_thw)[0]`` for one image (``grid_thw``: one row), evaluated in slices (``slice_s`` <= 0:
    no yields)."""
    import mlx.core as mx

    hidden = vt.patch_embed(pixel_values) + vt.fast_pos_embed_interpolate(grid_thw)
    rotary = vt.rot_pos_emb(grid_thw)
    n = hidden.shape[0]
    hidden = hidden.reshape(n, -1)
    rotary = rotary.reshape(n, -1)
    per_frame = grid_thw[0, 1] * grid_thw[0, 2]
    cu_seqlens = mx.cumsum(
        mx.repeat(per_frame, int(grid_thw[0, 0])).astype(mx.int32), axis=0
    )
    cu_seqlens = mx.pad(cu_seqlens, (1, 0), mode="constant", constant_values=0)
    last = time.perf_counter()
    for blk in vt.blocks:
        hidden = blk(hidden, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary)
        mx.eval(hidden)
        if slice_s > 0 and time.perf_counter() - last >= slice_s:
            yield
            last = time.perf_counter()
    out = vt.merger(hidden)
    mx.eval(out)
    return out
