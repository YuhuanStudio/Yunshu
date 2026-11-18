"""The Gemma-4 assistant drafter of the round driver's generic layer (``YUNSHU_GEMMA4_ASSISTANT``).

It reads the target's last hidden state and the target's own shared K/V (``Gemma4AssistantProposer.propose_chain``).
The driver captures the hidden state of every step of a lone row (``GenericBatch.hidden``) and hands the kept
position to ``carry``. ``load_assistant`` is the loader the formats table ``drafter_loaders`` names; the round
driver asks the returned handle for a row's drafter and never names the family.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import mlx.core as mx

from yunshu_engine.round_driver.ngram import NgramDrafter

logger = logging.getLogger(__name__)

_NO_PROPOSER = object()


class AssistantDrafter(NgramDrafter):
    name = mode = "gemma4-assistant"
    needs_hidden = True
    needs_target_cache = True
    # the proposal reads only its own row's target KV (cache view) and hidden state: rows draft side by side
    lone_only = False

    def __init__(self, proposer: Any) -> None:
        super().__init__("gemma4-assistant", proposer=_NO_PROPOSER)
        self.assistant = proposer
        self.hidden: mx.array | None = None  # target hidden at the last cached position
        self.cache: list | None = (
            None  # the row's target cache (set by the driver each step)
        )

    def carry(self, hidden: mx.array | None) -> None:
        if hidden is not None and hidden.ndim == 1:
            hidden = hidden[None]
        self.hidden = hidden

    def _propose(self, context: list[int], room: int) -> list[int]:
        cache, hidden = self.cache, self.hidden
        if cache is None or hidden is None:
            return []
        sl, fl = self.assistant.sliding_kv_layer, self.assistant.full_kv_layer
        kv = {sl: tuple(cache[sl].state), fl: tuple(cache[fl].state)}
        offset = int(cache[fl].offset) - 1
        return self.assistant.propose_chain(context[-1], hidden, kv, offset, k=room)  # type: ignore[return-value,no-any-return]


class AssistantHandle:
    """The loaded assistant, shared by every row; ``drafter()`` makes a row's drafter."""

    def __init__(self, proposer: Any) -> None:
        self.proposer = proposer

    def drafter(self) -> AssistantDrafter:
        return AssistantDrafter(self.proposer)


def load_assistant(lm: Any, model_path: str, assistant_dir: str) -> AssistantHandle:
    """Load the assistant for the target ``lm``; raises when it was asked for and cannot load (no silent run without it)."""
    try:
        from yunshu_engine.gemma4_assistant import Gemma4AssistantProposer

        tm = lm.model
        tcfg = json.loads((Path(model_path) / "config.json").read_text())
        embed = tm.embed_tokens
        weight = embed.weight
        if hasattr(
            embed, "scales"
        ):  # quantized embedding: the drafter needs the dense table
            weight = mx.dequantize(
                embed.weight,
                embed.scales,
                getattr(embed, "biases", None),
                embed.group_size,
                embed.bits,
            )
        assistant = Gemma4AssistantProposer.from_paths(
            assistant_dir, weight, float(getattr(tm, "embed_scale", 1.0)), tcfg
        )
        logger.info(
            "Round driver: Gemma-4 assistant drafter loaded from %s", assistant_dir
        )
    except Exception as exc:
        raise RuntimeError(
            f"Gemma-4 assistant drafter requested ({assistant_dir}) but failed to load: {exc}"
        ) from exc
    return AssistantHandle(assistant)
