# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/speculative/drafters/deepseek_v4_dspark/deepseek_v4_dspark.py @ 0.7.12
"""DSpark block drafter of the generic layer: the draft head a DeepSeek-V4-Flash checkpoint ships.

The checkpoint's ``mtp.<stage>.*`` tensors (three MoE stages, ``main_proj`` over the target's layers
``dspark_target_layer_ids``, a low-rank Markov head) are not a one-layer MTP: the head drafts a whole block
in ONE forward from the target's tap hiddens (the DFlash contract). The stock loader drops them
(``sanitize`` skips ``mtp.``); ``load`` reads them from the served checkpoint, already in MLX layout and
quantized per module (the config's ``quantization`` table), into the upstream drafter module.

Per row the drafter keeps its own ring of context (``RotatingKVCache(128)`` per stage): every position the
target commits contributes its tap hidden once (``absorb``), rejected draft positions never enter the
ring, so the drafter has nothing to roll back. A proposal feeds the rows absorbed since the last one with
the anchor token (the row's pending token) and noise tokens, and reads the block through the Markov head.
Drafts only decide how many tokens a window can commit, never which: the target verifies (greedy rows).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from yunshu_engine.round_driver.ngram import NgramDrafter

logger = logging.getLogger(__name__)

_NO_PROPOSER = object()
MAX_BLOCK = 4  # drafts per window (the head's block is 5 positions; verifying deep costs routed experts)


def detect(model_path: str) -> dict | None:
    """The checkpoint's DSpark settings (config fields + the stage count in the weight index), else None."""
    root = Path(model_path)
    try:
        cfg = json.loads((root / "config.json").read_text())
        index = json.loads((root / "model.safetensors.index.json").read_text())
    except (OSError, ValueError):
        return None
    taps = cfg.get("dspark_target_layer_ids")
    if not taps:
        return None
    stages = {
        int(k.split(".")[1])
        for k in index.get("weight_map", {})
        if k.startswith("mtp.") and k.split(".")[1].isdigit()
    }
    if not stages or stages != set(range(len(stages))):
        return None
    return {"config": cfg, "stages": len(stages), "index": index["weight_map"]}


def head_bytes(model_path: str, index: dict) -> int:
    """Bytes the head's ``mtp.*`` tensors take once loaded (they stay quantized as stored): summed from the
    safetensors headers, no weights read."""
    import struct

    root = Path(model_path)
    total = 0
    for shard in sorted({v for k, v in index.items() if k.startswith("mtp.")}):
        with open(root / shard, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        for key, meta in header.items():
            if key.startswith("mtp."):
                lo, hi = meta["data_offsets"]
                total += hi - lo
    return total


def _quant_table(cfg: dict, stages: int) -> dict[str, dict]:
    """Per-module quantization of the drafter (checkpoint names ``mtp.N.x`` -> drafter ``stages.N.x``)."""
    table = cfg.get("quantization") or cfg.get("quantization_config") or {}
    out: dict[str, dict] = {}
    for key, value in table.items():
        if key.startswith("mtp.") and isinstance(value, dict):
            _, n, rest = key.split(".", 2)
            out[f"stages.{n}.{rest}"] = value
    return out


def draft_config_dict(cfg: dict, stages: int) -> dict:
    """Upstream ``ModelConfig`` input. It reads the taps / block / rank from the FLAT dict only (the text
    config drops them), and ``main_proj`` is hidden x len(taps) wide, so they are passed explicitly."""
    return {
        "model_type": "deepseek_v4_dspark",
        "text_config": cfg,
        "n_mtp_layers": stages,
        "target_layer_ids": list(cfg["dspark_target_layer_ids"]),
        "mask_token_id": int(cfg.get("dspark_noise_token_id", 0) or 0),
        "markov_rank": int(cfg.get("dspark_markov_rank", 256) or 256),
        "block_size": int(cfg.get("dspark_block_size", 0) or 0) + 1,
    }


class DSparkHead:
    """The loaded drafter, shared by every row (per-row state lives in ``DSparkDrafter``)."""

    def __init__(self, model: Any, taps: tuple[int, ...], block: int) -> None:
        self.model = model
        self.taps = taps
        self.block = block  # proposal length the head was trained for

    def drafter(self) -> DSparkDrafter:
        return DSparkDrafter(self)

    @classmethod
    def load(
        cls, model_path: str, language_model: Any, room_bytes: int | None = None
    ) -> DSparkHead:
        import mlx.nn as nn
        from mlx_vlm.speculative.drafters.deepseek_v4_dspark import (
            DeepseekV4DsparkDraftModel,
            ModelConfig,
        )

        found = detect(model_path)
        if found is None:
            raise ValueError(f"{model_path}: no DSpark tensors")
        cfg, stages, weight_map = found["config"], found["stages"], found["index"]
        need = head_bytes(model_path, weight_map)
        if room_bytes is not None and need > room_bytes:
            raise MemoryError(
                f"the DSpark head needs {need / 2**30:.1f} GiB resident but only {max(room_bytes, 0) / 2**30:.1f} GiB "
                "is free under the memory reserve (it would swap): set YUNSHU_GENERIC_HEAD=off"
            )
        draft_cfg = ModelConfig.from_dict(draft_config_dict(cfg, stages))
        model = DeepseekV4DsparkDraftModel(draft_cfg)
        table = _quant_table(cfg, stages)
        default = {
            k: (cfg.get("quantization") or {}).get(k)
            for k in ("group_size", "bits", "mode")
        }

        root = Path(model_path)
        weights: dict[str, mx.array] = {}
        for shard in sorted({v for k, v in weight_map.items() if k.startswith("mtp.")}):
            for key, value in cast(
                dict[str, mx.array], mx.load(str(root / shard))
            ).items():
                if key.startswith("mtp."):
                    weights[key] = value
        mapped: dict[str, mx.array] = {}
        for key, value in weights.items():
            _, n, rest = key.split(".", 2)
            if rest.startswith("confidence_head."):
                continue  # the DFlash loop does not read it
            if rest.startswith("markov_head."):
                mapped[rest] = value
            else:
                mapped[f"stages.{n}.{rest}"] = value

        def predicate(path: str, module: Any) -> Any:
            if f"{path}.scales" not in mapped:
                return False
            return table.get(path) or {k: v for k, v in default.items() if v}

        nn.quantize(model, class_predicate=predicate)
        from mlx.utils import tree_flatten

        have = {
            k for k, _ in cast(list[tuple[str, Any]], tree_flatten(model.parameters()))
        }
        missing = sorted(have - set(mapped))
        extra = sorted(set(mapped) - have)
        if missing or extra:
            raise ValueError(
                f"DSpark head does not match the checkpoint: missing {missing[:6]}, unexpected {extra[:6]}"
            )
        model.load_weights(list(mapped.items()))
        model.eval()
        mx.eval(model.parameters())
        lm = language_model
        model.bind(lm)
        return cls(model, tuple(draft_cfg.target_layer_ids), draft_cfg.proposal_length)


def load_head(
    model_path: str, lm: Any, mtp_head: Any, room_bytes: int | None
) -> DSparkHead:
    """The checkpoint's own DSpark head (``YUNSHU_GENERIC_HEAD``); a failed load raises, never a silent run without it."""
    try:
        head = DSparkHead.load(model_path, lm, room_bytes)
    except Exception as exc:
        raise RuntimeError(
            f"checkpoint DSpark head requested (YUNSHU_GENERIC_HEAD) but failed to load: {exc}"
        ) from exc
    logger.info(
        "Round driver: checkpoint DSpark head loaded (%d stages, taps %s)",
        len(head.model.stages),
        list(head.taps),
    )
    return head


class DSparkDrafter(NgramDrafter):
    name = mode = "dspark"
    lone_only = False  # the ring is the row's own: rows draft side by side

    def __init__(self, head: DSparkHead) -> None:
        super().__init__("dspark", proposer=_NO_PROPOSER)
        self.head = head
        self.taps = head.taps
        from yunshu_engine import settings

        want = settings.get(
            "YUNSHU_MTP_BLOCK_SIZE"
        )  # window length incl. the pending token
        self.k = min(head.block, MAX_BLOCK, (want - 1) if want else MAX_BLOCK)
        self.cache: list = head.model.make_cache()
        self.pending: list[
            mx.array
        ] = []  # context rows absorbed since the last proposal

    def absorb(self, hidden: Any) -> None:
        if hidden is not None and hidden.shape[0]:
            self.pending.append(hidden)

    def _propose(self, context: list[int], room: int) -> list[int]:
        if not self.pending:
            return []
        rows = (
            self.pending[0] if len(self.pending) == 1 else mx.concatenate(self.pending)
        )
        self.pending = []
        room = min(room, self.head.block)
        anchor = mx.array([context[-1]], dtype=mx.int32)
        # draft_block returns ``block_size - 1`` tokens after the anchor
        out = self.head.model.draft_block(
            anchor,
            rows[None],
            self.cache,
            room + 1,
            lambda logits: mx.argmax(logits, axis=-1),
            mx.int32,
        )
        return [int(t) for t in out[0].tolist()]
