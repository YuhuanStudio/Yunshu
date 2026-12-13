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
