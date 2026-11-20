# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/speculative/drafters/qwen3_dflash/dflash.py @ 0.7.12 (the DFlash draft model)
"""DFlash speculator of the generic layer: a ``speculators`` DFlash checkpoint (DeepSeek-V4-Flash's 5-layer drafter).

The checkpoint is the DFlash contract of mlx-vlm's ``DFlashDraftModel`` with three differences the loader adapts:
``fc`` reads the target's WHOLE hyper-connection stream of each tapped layer (``len(taps) * hc_mult * hidden``
inputs, ``kernels.hc_tap``), not the DSpark mean; its logits cover a reduced draft vocabulary mapped back to the
target vocabulary by ``d2t`` (target id = draft id + ``d2t[draft id]``); and its config is the nested
``transformer_layer_config`` of the ``speculators`` library, converted to ``DFlashConfig``.

Per row it works like the DSpark drafter: every position the target commits contributes its tap row once
(``absorb``), a proposal feeds the rows absorbed since the last one with the anchor token and mask tokens,
rejected draft positions never enter the draft's ring. Drafts only decide how many tokens a window can commit.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from .ngram import NgramDrafter

logger = logging.getLogger(__name__)

_NO_PROPOSER = object()
MAX_BLOCK = (
    7  # drafts per window (the block is 8 positions: the anchor and up to 7 masks)
)
PROMPT_TAIL = 256  # prompt positions whose taps reach the draft's context (older ones are dropped)


def detect(path: str) -> dict | None:
    """The ``speculators`` DFlash config of ``path`` (a directory), else None."""
    root = Path(path)
    try:
        cfg = json.loads((root / "config.json").read_text())
    except (OSError, ValueError):
        return None
    if (
        cfg.get("speculators_model_type") != "dflash"
        or "transformer_layer_config" not in cfg
    ):
        return None
    if not (root / "model.safetensors").is_file():
        return None
    return cast(dict, cfg)


def draft_config_dict(cfg: dict) -> dict:
    """``DFlashConfig`` input from the speculators config."""
    tl = cfg["transformer_layer_config"]
    rope = dict(tl.get("rope_parameters") or {})
    flat = {
        "hidden_size": tl["hidden_size"],
        "intermediate_size": tl["intermediate_size"],
        "num_hidden_layers": tl["num_hidden_layers"],
        "num_attention_heads": tl["num_attention_heads"],
        "num_key_value_heads": tl["num_key_value_heads"],
        "head_dim": tl["head_dim"],
        "rms_norm_eps": tl.get("rms_norm_eps", 1e-6),
        "vocab_size": tl["vocab_size"],
        "max_position_embeddings": tl["max_position_embeddings"],
        "rope_theta": rope.get("rope_theta", 10000.0),
        "attention_bias": bool(tl.get("attention_bias", False)),
        "tie_word_embeddings": bool(tl.get("tie_word_embeddings", False)),
        "block_size": int(cfg["block_size"]),
        "mask_token_id": int(cfg["mask_token_id"]),
        "target_layer_ids": list(cfg["aux_hidden_state_layer_ids"]),
        "layer_types": list(tl["layer_types"]),
        "sliding_window": tl.get("sliding_window"),
        # sliding-window layers attend causally unless the speculator says otherwise
        "is_causal": not bool(cfg.get("sliding_window_non_causal", False)),
    }
    return flat


class DFlashHead:
    """The loaded speculator, shared by every row (per-row state lives in ``DFlashDrafter``)."""

    label = "draftlm"  # engaged mode name: a separate draft model selected by YUNSHU_DRAFT_MODEL

    def __init__(
        self, model: Any, taps: tuple[int, ...], block: int, target_ids: mx.array
    ) -> None:
        self.model = model
        self.taps = taps
        self.block = block  # proposal positions the speculator was trained for (incl. the anchor)
        self.target_ids = (
            target_ids  # [draft vocab]: target token id of every draft token
        )

    def drafter(self) -> DFlashDrafter:
        return DFlashDrafter(self)

    @classmethod
    def load(cls, path: str, language_model: Any) -> DFlashHead:
        import mlx.nn as nn
        from mlx_vlm.speculative.drafters.qwen3_dflash import (
            DFlashDraftModel,
            ModelConfig,
        )

        from ..kernels import hc_tap

        cfg = detect(path)
        if cfg is None:
            raise ValueError(f"{path}: not a speculators DFlash checkpoint")
        dcfg = ModelConfig.from_dict(draft_config_dict(cfg))
        model = DFlashDraftModel(dcfg)
        hc = int(cfg["transformer_layer_config"].get("hc_mult", 1))
        taps = tuple(int(i) for i in dcfg.target_layer_ids)
        # fc reads the whole stream of every tapped layer, not hidden_size per layer
        model.fc = nn.Linear(
            len(taps) * hc * dcfg.hidden_size, dcfg.hidden_size, bias=False
        )
        draft_vocab = int(cfg["draft_vocab_size"])
        model.embed_tokens = nn.Embedding(dcfg.vocab_size, dcfg.hidden_size)
        model.lm_head = nn.Linear(dcfg.hidden_size, draft_vocab, bias=False)
        weights = cast(
            dict[str, mx.array], mx.load(str(Path(path) / "model.safetensors"))
        )
        d2t = weights.pop("d2t")
        weights.pop("t2d", None)
        mapped = {
            ("lm_head.weight" if k == "lm_head.weight" else k): v
            for k, v in weights.items()
        }
        from mlx.utils import tree_flatten

        have = {
            k for k, _ in cast(list[tuple[str, Any]], tree_flatten(model.parameters()))
        }
        missing, extra = sorted(have - set(mapped)), sorted(set(mapped) - have)
        if missing or extra:
            raise ValueError(
                f"DFlash speculator does not match its checkpoint: missing {missing[:6]}, unexpected {extra[:6]}"
            )
        model.load_weights(list(mapped.items()))
        model.eval()
        mx.eval(model.parameters())
        target_ids = (
            mx.arange(draft_vocab, dtype=mx.int32) + d2t.astype(mx.int32)
        ).astype(mx.int32)
        mx.eval(target_ids)
        hc_tap.install(language_model, list(taps))
        return cls(model, taps, int(dcfg.block_size), target_ids)


class DFlashDrafter(NgramDrafter):
    name = mode = "dflash-row"
    lone_only = False  # the ring is the row's own: rows draft side by side
    tap_full = (
        True  # the tap rows are the whole hyper-connection streams (kernels.hc_tap)
    )
    window = PROMPT_TAIL

    def __init__(self, head: DFlashHead) -> None:
        super().__init__("dflash-row", proposer=_NO_PROPOSER)
        self.head = head
        self.taps = head.taps
        from yunshu_engine import settings

        want = settings.get(
            "YUNSHU_MTP_BLOCK_SIZE"
        )  # window length incl. the pending token
        self.k = min(head.block - 1, MAX_BLOCK, (want - 1) if want else MAX_BLOCK)
        self.cache: list = head.model.make_cache()
        self.pending: list[mx.array] = []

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
        room = min(room, self.head.block - 1)
        anchor = mx.array([context[-1]], dtype=mx.int32)
        out = self.head.model.draft_block(
            anchor,
            rows[None],
            self.cache,
            room + 1,
            lambda logits: mx.argmax(logits, axis=-1),
            mx.int32,
        )
        tokens = self.head.target_ids[out[0]]
        return [int(t) for t in cast(list, tokens.tolist())]
