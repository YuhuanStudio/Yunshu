# Upstream (extended): Blaizzy/mlx-vlm (MIT) speculative/drafters/qwen3_dflash @ v0.8.6
"""A first-generation DFlash drafter (z-lab's Qwen3 block, no convolutions, no candidate selector) on the DFlash2 draft path.

The packed batch, the ring and the draft tree read a drafter through the DFlash2 names. A plain DFlash checkpoint has the same
backbone and lacks three of them, and each has a neutral value: a layer's convolutions pass the hidden state on, the selector
scores a candidate by its logit alone (every pairwise edge is zero), the embedding scale is one. ``adapt`` gives the loaded
drafter those. Drafts are verified, so none of this can change a reply.

Two things of such a checkpoint need care. Its last layer may be full attention; the batch keeps a bounded context, so that
layer reads the other layers' window (the drafter's long memory is cut, not the model's). And a fine-tuned one may ship its own
vector for the mask token (``mask_embedding.pt``, one bf16 tensor); without it almost no proposal lands.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

logger = logging.getLogger(__name__)
TOP_K = 16  # candidates per position the tree may branch on (DFlash2's own default)


class _Through:
    """The convolution of a layer that has none."""

    def prepare(self, x: mx.array) -> tuple[mx.array, mx.array]:
        return x, x[:, :0]

    def finish(self, x: mx.array, _kernel: mx.array) -> mx.array:
        return x


class _UnarySelector:
    """Candidate scores without pairwise edges: the draft tree ranks by the logits."""

    top_k = TOP_K

    def hidden_projection(self, hidden: mx.array) -> mx.array:
        return mx.zeros((*hidden.shape[:-1], 1), dtype=mx.float32)

    def successor_codebook(self, ids: mx.array) -> mx.array:
        return mx.zeros((*ids.shape, 1), dtype=mx.float32)

    predecessor_codebook = successor_codebook

    def select(self, _hidden, logits, _anchor, sampler) -> mx.array:
        ids: mx.array = sampler(logits)
        return ids


def read_mask_embedding(directory: str | Path, width: int) -> mx.array | None:
    """The one tensor of ``mask_embedding.pt``, read as raw bytes: a ``.pt`` is a zip whose pickle is not run here."""
    path = Path(directory) / "mask_embedding.pt"
    if not path.exists():
        return None
    with zipfile.ZipFile(path) as z:
        raw = [n for n in z.namelist() if n.split("/")[-2:-1] == ["data"]]
        order = [n for n in z.namelist() if n.endswith("/byteorder")]
        if len(raw) != 1 or (order and z.read(order[0]).strip() != b"little"):
            raise ValueError(f"{path}: not one little-endian tensor")
        data = z.read(raw[0])
        kinds = z.read(next(n for n in z.namelist() if n.endswith("/data.pkl")))
    if b"BFloat16Storage" in kinds and len(data) == 2 * width:
        return mx.array(np.frombuffer(data, dtype=np.uint16)).view(mx.bfloat16)
    if b"FloatStorage" in kinds and len(data) == 4 * width:
        return mx.array(np.frombuffer(data, dtype=np.float32)).astype(mx.bfloat16)
    raise ValueError(f"{path}: {len(data)} bytes are not {width} bf16 or fp32 values")


def is_plain(drafter: Any) -> bool:
    from mlx_vlm.speculative.drafters.qwen3_dflash.dflash import DFlashDraftModel

    return type(drafter) is DFlashDraftModel


def adapt(drafter: Any, directory: str | Path) -> Any:
    """``drafter`` with the DFlash2 names (itself when it has them already)."""
    if not is_plain(drafter):
        return drafter
    config = drafter.config
    window = getattr(config, "sliding_window", None)
    if window is None:
        raise ValueError(
            "a DFlash drafter without any sliding window reads the whole prompt: not served on the packed layer"
        )
    base = type(drafter)
    vector = read_mask_embedding(directory, int(config.hidden_size))
    mask_id = int(config.mask_token_id)

    class PlainDFlash(base):  # type: ignore[misc, valid-type]
        def _embed_input_tokens(self, inputs: mx.array) -> mx.array:
            h: mx.array = super()._embed_input_tokens(inputs)
            if vector is None:
                return h
            return mx.where((inputs == mask_id)[..., None], vector.astype(h.dtype), h)

    drafter.__class__ = PlainDFlash
    unbounded = [
        i for i, t in enumerate(config.layer_types) if t != "sliding_attention"
    ]
    config.layer_types = ["sliding_attention"] * len(drafter.layers)
    for layer in drafter.layers:
        layer.self_attn.is_sliding, layer.self_attn.sliding_window = True, int(window)
        # not parameters: plain attributes beside the module tree
        object.__setattr__(layer, "attention_conv", _Through())
        object.__setattr__(layer, "mlp_conv", _Through())
    object.__setattr__(drafter, "candidate_selector", _UnarySelector())
    logger.info(
        "DFlash drafter without convolutions and selector: %d layers, context %d%s, %s",
        len(drafter.layers),
        window,
        f" (also for the full-attention layers {unbounded})" if unbounded else "",
        "own mask embedding"
        if vector is not None
        else "the target's embedding of the mask token",
    )
    return drafter


__all__ = ["adapt", "is_plain", "read_mask_embedding"]
