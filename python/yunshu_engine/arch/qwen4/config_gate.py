"""Load-time config normalisation and refusals for the Qwen4 (Flash-Next) family: one place, no patch of mlx-vlm.

``normalize_config`` runs on the raw config.json dict before mlx-vlm builds its dataclasses; every refusal names the
key and the value. ``check_ple_weights`` runs on the checkpoint's tensor names/values before the PLE table is dropped.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

SPARSE_LAYER = "qwen_sparse_attention"
INDEXER_KEYS = (
    "indexer_n_heads",
    "indexer_kv_heads",
    "indexer_head_dim",
    "indexer_budget",
    "indexer_compress_ratio",
)
# the fused QSA kernels' shapes (kernels/qsa_sparse_prefill.py: D, KV, BLOCK, TOPK; query heads in SUPPORTED_HEADS)
KERNEL_HEADS = (16, 24)
KERNEL_SHAPE = {
    "head_dim": 256,
    "num_key_value_heads": 2,
    "indexer_compress_ratio": 4,
}
KERNEL_TOPK = 512


class Qwen4ConfigError(ValueError):
    """A Qwen4 checkpoint config this engine cannot run; the message names the key and value."""


def _text(config: Mapping[str, Any]) -> dict | None:
    text = config.get("text_config")
    return text if isinstance(text, dict) else None


def normalize_config(config: dict) -> list[str]:
    """Normalise ``config['text_config']`` in place and return the notes logged; raises Qwen4ConfigError."""
    text = _text(config)
    if text is None:
        return []
    notes: list[str] = []

    # Q4R-9: a null indexer is a dense Qwen4 (transformers allows it); mlx-vlm would fail with a QSA message
    null = [k for k in INDEXER_KEYS if k in text and text[k] is None]
    if null:
        raise Qwen4ConfigError(
            "Qwen4 dense attention (indexer disabled) is not supported: text_config "
            + ", ".join(f"{k}=null" for k in null)
        )

    # Q4R-7: transformers names the sparse layer type "indexed_attention"; mlx-vlm only knows qwen_sparse_attention
    types = text.get("layer_types")
    if isinstance(types, list) and "indexed_attention" in types:
        text["layer_types"] = [
            SPARSE_LAYER if t == "indexed_attention" else t for t in types
        ]
        notes.append(
            f"layer_types: indexed_attention -> {SPARSE_LAYER} ({types.count('indexed_attention')} layers)"
        )

    # Q4R-8: unset output_gate_type is the HF/mlx-lm rule (hidden_act, default silu), not mlx-vlm's sigmoid
    if text.get("output_gate_type") is None:
        gate = text.get("hidden_act") or "silu"
        text["output_gate_type"] = gate
        notes.append(
            f"output_gate_type unset: using hidden_act={gate!r} (the transformers/mlx-lm reference rule; mlx-vlm's own default is 'sigmoid')"
        )

    # Q4R-11: the PLE n-gram hash pads with eos_token_id[0] (HF reference; llama.cpp takes the last)
    eos = text.get("eos_token_id")
    if isinstance(eos, list):
        if not eos:
            raise Qwen4ConfigError(
                "text_config eos_token_id=[] (empty list): the PLE hash needs an eos id"
            )
        if len(eos) > 1:
            notes.append(
                f"eos_token_id={eos} is a list: the PLE n-gram hash uses eos_token_id[0]={eos[0]} (HF reference)"
            )

    # Q4R-9: shapes the fused QSA kernels were written for; other shapes run upstream's kernels (counted fallback)
    heads, kv = text.get("num_attention_heads"), text.get("num_key_value_heads")
    if isinstance(heads, int) and isinstance(kv, int) and kv > 0 and heads % kv:
        raise Qwen4ConfigError(
            f"num_attention_heads={heads} is not a multiple of num_key_value_heads={kv}"
        )
    budget, ratio = (
        text.get("indexer_budget", 2048),
        text.get("indexer_compress_ratio", 4),
    )
    if (
        isinstance(budget, int)
        and isinstance(ratio, int)
        and ratio > 0
        and budget % ratio == 0
    ):
        want = {
            **KERNEL_SHAPE,
            "indexer_budget": KERNEL_TOPK * KERNEL_SHAPE["indexer_compress_ratio"],
        }
        have = {
            "head_dim": text.get("head_dim", 256),
            "num_attention_heads": heads,
            "num_key_value_heads": kv,
            "indexer_compress_ratio": ratio,
            "indexer_budget": budget,
        }
        off = [f"{k}={have[k]} (kernel {want[k]})" for k in want if have[k] != want[k]]
        if heads not in KERNEL_HEADS:
            off.insert(
                0,
                f"num_attention_heads={heads} (kernel {'/'.join(map(str, KERNEL_HEADS))})",
            )
        if off:
            notes.append(
                "fused QSA prefill/decode kernels are shaped for other values: "
                + ", ".join(off)
                + "; upstream's kernels will run"
            )
    for note in notes:
        logger.warning("Qwen4 config: %s", note)
    return notes


_PLE_KEY = re.compile(
    r"layers\.(\d+)\.ple\.ple_embedding\.(layer_multipliers|ngram_heads_vocab_sizes|ngram_heads_offsets)$"
)
_SHARD_KEY = re.compile(
    r"layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shards\.(\d+)\."
)


def expected_ple_constants(
    text: Mapping[str, Any], ple_layer_index: int
) -> dict[str, list[int]]:
    """The hash constants mlx-vlm rebuilds from config for one PLE layer (its own functions, evaluated on the CPU)."""
    import mlx.core as mx

    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    lang = qwen4_first_module("language")
    if lang is None:
        raise Qwen4ConfigError(
            "no Qwen4 language module in mlx-vlm to rebuild the PLE hash constants"
        )
    ngram, heads = int(text.get("ngram_size", 3)), int(text.get("heads_per_ngram", 8))
    base = int(text.get("ngram_vocab_size_base", 20_000_000))
    n_heads = (ngram - 1) * heads
    with mx.stream(mx.cpu):
        mult = lang._build_layer_multipliers(
            int(text["vocab_size"]), ngram, ple_layer_index, int(text.get("seed", 1234))
        ).tolist()
    sizes, offsets, total = [], [], 0
    for h in range(n_heads):
        size = lang._find_nth_prime_after(base - 1, ple_layer_index * n_heads + h + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    return {
        "layer_multipliers": mult,
        "ngram_heads_vocab_sizes": sizes,
        "ngram_heads_offsets": offsets,
    }


def check_ple_weights(config: dict, weights: Mapping[str, Any]) -> list[str]:
    """Q4R-10: the checkpoint's PLE hash constants must equal the ones rebuilt from config; the shard count the files
    carry decides ``split_ngram_parts`` (unset: set from the files; set and different: refuse)."""
    import time

    import numpy as np

    t0 = time.perf_counter()
    text = _text(config)
    if text is None or not text.get("ple_layer_ids"):
        return []
    ids = sorted(set(text["ple_layer_ids"]))
    notes: list[str] = []
    seen: dict[tuple[int, str], Any] = {}
    shards: dict[int, set[int]] = {}
    for key, value in weights.items():
        m = _PLE_KEY.search(key)
        if m:
            seen[(int(m.group(1)), m.group(2))] = value
        m = _SHARD_KEY.search(key)
        if m:
            shards.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
    for pos, lid in enumerate(ids):
        if not any(layer == lid - 1 for layer, _ in seen):
            continue  # a pack without stored constants (the model rebuilds them)
        want = expected_ple_constants(text, pos)
        for name, expect in want.items():
            got = seen.get((lid - 1, name))
            if got is None:
                continue
            got_list = np.asarray(got).astype(np.int64).reshape(-1).tolist()
            if got_list != expect:
                raise Qwen4ConfigError(
                    f"PLE constant {name} of layer {lid - 1} differs from the one rebuilt from config "
                    f"(checkpoint {got_list[:3]}.., config {expect[:3]}..): check seed={text.get('seed', 1234)}, "
                    f"ngram_size={text.get('ngram_size', 3)}, heads_per_ngram={text.get('heads_per_ngram', 8)}, "
                    f"ngram_vocab_size_base={text.get('ngram_vocab_size_base', 20_000_000)}"
                )
    verified = sorted({layer for layer, _ in seen})
    if verified:
        logger.info(
            "Qwen4 PLE hash constants verified (%d layers, %.1f ms)",
            len(verified),
            (time.perf_counter() - t0) * 1e3,
        )
    # a view that links only some shard files (ple-ssd packs, or a table already read from a manifest) shows a partial set:
    # the count is judged only when every layer's indices are exactly 0..n-1 and the table is read from these files
    if text.get("ple_storage") or any(s != set(range(len(s))) for s in shards.values()):
        shards = {}
    counts = {len(s) for s in shards.values()}
    if len(counts) > 1:
        raise Qwen4ConfigError(
            f"PLE layers carry different shard counts {sorted(counts)}"
        )
    if counts:
        n = counts.pop()
        given = text.get("split_ngram_parts")
        if given is None:
            text["split_ngram_parts"] = n
            notes.append(
                f"split_ngram_parts unset: {n} shards found in the checkpoint files (mlx-vlm's default would be 128)"
            )
        elif int(given) != n:
            raise Qwen4ConfigError(
                f"split_ngram_parts={given} but the checkpoint files hold {n} PLE shards per layer"
            )
    for note in notes:
        logger.warning("Qwen4 config: %s", note)
    return notes
