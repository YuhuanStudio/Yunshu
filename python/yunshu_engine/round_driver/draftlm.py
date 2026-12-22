"""Model drafters of the round driver's generic layer: a separate draft LM and the Gemma-4 assistant.

Both plug in exactly where the model-free n-gram drafter does (``ngram.NgramDrafter``): a per-row
object whose ``propose(context, room)`` returns up to ``room`` draft tokens after the row's pending
token; the driver feeds ``[pending, *drafts]`` as one window of the model's own forward, keeps the
prefix whose top-1 equals the draft and trims the rejected tail (lone row, trimmable cache; see
``RoundDriver._ngram_window``). The back-off (cool-down after misses, plain decode while windows are
slower than plain steps) is the base class's. Greedy rows only, the same guarantee as the n-gram
drafter: every kept token is the model's own top-1 over the window.

* ``DraftLMDrafter``: an ordinary mlx-lm checkpoint (``YUNSHU_DRAFT_MODEL``) drafting greedily. Per row
  it keeps its own KV cache over the row's context and re-feeds what the row accepted since its last
  proposal (one batched forward), then chains ``room - 1`` single-token steps and trims them again.
* ``AssistantDrafter``: the Gemma-4 assistant (``YUNSHU_GEMMA4_ASSISTANT``), which reads the target's
  last hidden state and the target's own shared K/V (``Gemma4AssistantProposer.propose_chain``). The
  driver captures the hidden state of every step of a lone row (``GenericBatch.hidden``) and hands the
  kept position to ``carry``.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, cast

import mlx.core as mx

from .ngram import NgramDrafter

logger = logging.getLogger(__name__)

PREFILL_CHUNK = 2048  # draft-model prompt chunk (bounds its prefill workspace)
_NO_PROPOSER = object()


class DraftLM:
    """The loaded draft model, shared by every row."""

    def __init__(self, model: Any, path: str = "") -> None:
        self.model = model
        self.path = path

    @classmethod
    def load(cls, path: str, target_vocab: int | None = None) -> DraftLM:
        from mlx_vlm.utils import get_model_path, load_model

        # a local directory or a Hugging Face repo id (downloaded like the text library's loader did)
        model = load_model(get_model_path(path)).language_model
        args = getattr(model, "args", None)
        vocab = getattr(args, "vocab_size", None)
        if target_vocab and vocab and int(vocab) != int(target_vocab):
            raise ValueError(
                f"draft model vocab {vocab} != target vocab {target_vocab}: a draft needs the target's tokenizer"
            )
        draft = cls(model, path)
        draft.new_cache()  # raises when the draft's cache cannot trim
        return draft

    def new_cache(self) -> list:
        from mlx_vlm.models.cache import make_prompt_cache

        cache = make_prompt_cache(self.model)
        if not all(c.is_trimmable() for c in cache):
            raise ValueError(
                "the draft model's cache cannot trim (rotating / recurrent): it cannot serve as a drafter"
            )
        return cast(list[Any], cache)


class DraftLMDrafter(NgramDrafter):
    name = mode = "draft-lm"

    def __init__(self, draft: DraftLM) -> None:
        super().__init__("draft-lm", proposer=_NO_PROPOSER)
        self.draft = draft
        self.cache: list | None = None
        self.fed = 0  # context tokens in the draft cache

    def _forward(self, tokens: list[int]) -> int:
        out = self.draft.model(mx.array(tokens, dtype=mx.int32)[None], cache=self.cache)
        # mlx-vlm's language model returns an output object
        logits = getattr(out, "logits", out)
        return int(mx.argmax(logits[0, -1]).item())  # type: ignore[arg-type]

    def _trim(self, n: int) -> None:
        if n > 0 and self.cache is not None:
            for c in self.cache:
                c.trim(n)

    def _propose(self, context: list[int], room: int) -> list[int]:
        if self.cache is None:
            self.cache = self.draft.new_cache()
        n = len(context)
        from .generic import _trimmable

        if not all(_trimmable(c, n - self.fed + room) for c in self.cache):
            # a rotating draft cache that would wrap cannot cut its chain back
            return []
        if (
            self.fed >= n
        ):  # the context is shorter than the draft's (never in a plain row): resync
            self._trim(self.fed - (n - 1))
            self.fed = n - 1
        feed = context[self.fed :]
        if len(feed) > PREFILL_CHUNK:
            # catching up with a long context: one span per round, so this decode step (every row's) never carries the
            # whole prefill; the row drafts once the draft cache reaches its context
            self._forward(feed[:PREFILL_CHUNK])
            self.fed += PREFILL_CHUNK
            return []
        d = 0
        for at in range(0, len(feed), PREFILL_CHUNK):
            d = self._forward(feed[at : at + PREFILL_CHUNK])
        drafts = [d]
        for _ in range(room - 1):
            d = self._forward([d])
            drafts.append(d)
        self._trim(len(drafts) - 1)
        self.fed = n
        return drafts


class RowDrafters:
    """What the driver draws a row's drafter from (built once per engine; ``None`` rows use n-gram)."""

    def __init__(
        self, draft_lm: DraftLM | None = None, assistant: Any = None, head: Any = None
    ) -> None:
        self.draft_lm = draft_lm
        self.assistant = assistant
        self.head = head  # the checkpoint's own head (it makes its own row drafter)

    def make(self) -> NgramDrafter | None:
        if self.assistant is not None:
            return cast("NgramDrafter | None", self.assistant.drafter())
        if self.draft_lm is not None:
            return DraftLMDrafter(self.draft_lm)
        if self.head is not None:
            return cast("NgramDrafter | None", self.head.drafter())
        return None


def _warn_unloaded_head(model_path: str) -> None:
    """A checkpoint that ships MTP tensors but whose family declares no head (and is no DSpark drafter) runs without
    drafting: counted and logged, never silent."""
    import json
    from pathlib import Path

    from .. import fallbacks
    from ..mtp_checkpoint import ships_mtp_tensors

    try:
        if json.loads((Path(model_path) / "config.json").read_text()).get(
            "dspark_target_layer_ids"
        ):
            return
    except (OSError, ValueError):
        pass
    if not ships_mtp_tensors(model_path):
        return
    msg = f"{model_path} ships MTP head tensors but no head format loaded them; rows decode without a drafter"
    logger.warning(msg)
    fallbacks.record("mtp_head_not_loaded", msg)


def build_row_drafters(
    lm: Any,
    model_path: str,
    draft_model: str | None,
    assistant_dir: str | None,
    checkpoint_head: bool = False,
    head_room_bytes: int | None = None,
    mtp_head: Any = None,
) -> RowDrafters | None:
    """The configured drafters for ``lm`` (a mlx-vlm language model); a drafter that was asked for and fails to load raises (no silent run without it).
    ``checkpoint_head``: also load the draft head the served checkpoint ships (DSpark), used when no
    explicit draft model / assistant is configured. ``mtp_head``: the family's declared MTP-head drafter
    (``arch.manifest.MtpHead``): a checkpoint that ships ``mtp.*`` tensors without one (and is no DSpark
    checkpoint) is an error, never a silent run without the head."""
    draft_lm = assistant = head = None
    cfg = getattr(lm, "config", None)
    if assistant_dir:
        from ..arch import formats

        module, name = formats.table("drafter_loaders")["assistant"]
        assistant = getattr(importlib.import_module(module), name)(
            lm, model_path, assistant_dir
        )
    if draft_model and assistant is not None:
        from .. import fallbacks

        fallbacks.record(
            "draft_model_ignored",
            f"the assistant drafter {assistant_dir} is set, so YUNSHU_DRAFT_MODEL={draft_model} is not used",
        )
    if draft_model and assistant is None:
        from . import dflash_row

        if dflash_row.detect(draft_model) is not None:
            try:
                head = dflash_row.DFlashHead.load(draft_model, lm)
                logger.info(
                    "Round driver: DFlash speculator loaded from %s (taps %s)",
                    draft_model,
                    list(head.taps),
                )
            except Exception as exc:
                raise RuntimeError(
                    f"DFlash speculator requested ({draft_model}) but failed to load: {exc}"
                ) from exc
            return RowDrafters(None, None, head)
    if draft_model and assistant is None:
        try:
            draft_lm = DraftLM.load(draft_model, getattr(cfg, "vocab_size", None))
            logger.info("Round driver: draft LM loaded from %s", draft_model)
        except Exception as exc:
            raise RuntimeError(
                f"draft model requested ({draft_model}) but failed to load: {exc}"
            ) from exc
    if checkpoint_head and draft_lm is None and assistant is None:
        from ..arch import formats
        from . import mtp_head as generic_head

        # family-owned heads first (the formats table), then the generic checkpoint MTP head
        kinds = [
            importlib.import_module(m)
            for m in formats.table("drafter_loaders")["checkpoint_heads"]
        ]
        for kind in (*kinds, generic_head):
            if kind.detect(model_path) is not None:
                head = kind.load_head(model_path, lm, mtp_head, head_room_bytes)
                break
    if draft_lm is None and assistant is None and head is None:
        if checkpoint_head and mtp_head is None:
            _warn_unloaded_head(model_path)
        return None
    return RowDrafters(draft_lm, assistant, head)
