"""Checkpoint loading for the MiniMax-H3 DiT: a safetensors file whose metadata carries ``quantization.bits`` /
``quantization.group_size`` and whose ``<module>.scales`` keys name the quantized linears (the layout of the
8-bit builds; any group size, 8 or 4 bit, loads the same way)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn

from .dit import BlockStreamer, DiTConfig, MiniMaxH3
from .tensors import load_tensors_with_metadata

_IGNORED = ("rope.inv_freq",)  # recomputed from the config, not a parameter


def read_dit_config(model_dir: str | Path) -> DiTConfig:
    """``config.json`` next to the weights if there is one, else the released geometry."""
    cfg = Path(model_dir) / "config.json"
    return (
        DiTConfig.from_json(json.loads(cfg.read_text()))
        if cfg.is_file()
        else DiTConfig()
    )


def load_dit(
    path: str | Path,
    cfg: DiTConfig | None = None,
    *,
    materialise: bool = True,
    stream: bool = False,
) -> MiniMaxH3:
    """Build the module tree, quantize the layers the file says are quantized, load, and (by default) read the weights
    into memory now: a lazily mapped 20 GB file faulting in mid-step is a stall the main LLM would feel.

    ``stream=True`` (SSD streaming): only the small non-block weights are read; each block's weights are read from the file
    when the forward pass reaches it and freed after it (``dit.BlockStreamer``). Resident: ~1 GB instead of 20.5 GB."""
    weights, meta = load_tensors_with_metadata(path)
    for name in _IGNORED:
        weights.pop(name, None)
    packed = {k[: -len(".scales")] for k in weights if k.endswith(".scales")}
    model = MiniMaxH3(cfg)
    if packed:
        nn.quantize(
            model,
            group_size=int(meta["quantization.group_size"]),
            bits=int(meta["quantization.bits"]),
            class_predicate=lambda p, _m: p in packed,
        )
    if stream:
        rest = {k: v for k, v in weights.items() if not k.startswith("blocks.")}
        model.load_weights(list(rest.items()), strict=False)
        mx.eval(list(rest.values()))
        model._streamer = BlockStreamer(str(path))
        return model
    model.load_weights(list(weights.items()), strict=True)
    if materialise:
        mx.eval(model.parameters())
    return model


def materialise_stepped(model: nn.Module, chunk_bytes: int = 1 << 30):
    """Generator: read a lazily loaded model's parameters into memory about ``chunk_bytes`` at a time, yielding between
    chunks so the engine can run a main-LLM decode round during a 20-30 GB read instead of stalling it for seconds."""
    from mlx.utils import tree_flatten

    pending, size = [], 0
    for _name, arr in cast(
        "list[tuple[str, mx.array]]", tree_flatten(model.parameters())
    ):
        pending.append(arr)
        size += arr.nbytes
        if size >= chunk_bytes:
            mx.eval(pending)
            pending, size = [], 0
            yield
    if pending:
        mx.eval(pending)


def dequantize_linears(model: nn.Module, dtype=mx.bfloat16) -> int:
    """Replace every ``QuantizedLinear`` in ``model`` by a dense ``Linear`` holding the dequantized weight (a lossless
    re-expression of the same q8 numbers in ``dtype``: bf16 holds an 8-bit affine value exactly only up to its 8 mantissa
    bits, so this is lossless for the weights as stored and trades 2x memory for a plain matmul). Returns the count."""
    count = 0
    for _name, parent in model.named_modules():
        for key, child in list(parent.children().items()):
            items = child if isinstance(child, list) else [child]
            for i, m in enumerate(items):
                if not isinstance(m, nn.QuantizedLinear):
                    continue
                w = mx.dequantize(
                    m.weight, m.scales, m.biases, group_size=m.group_size, bits=m.bits
                ).astype(dtype)
                dense = nn.Linear(w.shape[1], w.shape[0], bias="bias" in m)
                dense.weight = w
                if "bias" in m:
                    dense.bias = m.bias
                if isinstance(child, list):
                    child[i] = dense
                else:
                    setattr(parent, key, dense)
                count += 1
    mx.eval(model.parameters())
    return count
