"""Model layers of the round driver (M1): one object per model family, bound to one language model.

``RoundDriver`` takes a layer (``layer=``) and asks it for its drafters (head, DFlash batch, default draft
width) and its decode set (the batch rows join). The layer objects delegate to the functions the driver used
before, so the arithmetic and the construction order are unchanged.

The driver takes its layer as a required keyword (``layer=``); the engine passes one (``engine``,
``batch_runner``) built by ``build_layer`` (``arch/registry.py`` adapter order); its callers choose the layer,
and the engine's own rule is wider (``engine._round_driver_wanted``: spec family, lane self-test).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

import mlx.core as mx

from ..blocks import span

if TYPE_CHECKING:
    from .composed import ComposedLayer

SCORING_SPAN = (
    32  # prompt_logprobs (generic): one prompt span scores at most this many rows
)


@dataclass(frozen=True)
class LayerCaps:
    """What the driver may rely on for one layer (census section C; consumed from C2 on)."""

    split_invariant: bool
    replay: bool
    ngram: bool
    lazy_head: bool
    slot_decode: bool
    identity_logits: bool
    per_token_rows: bool
    fn_trace: bool  # Flash-Next span / decode-step telemetry (fn_span log lines)
    kv_int8: bool = False  # the decode set can hold int8 KV (YUNSHU_KV_PRECISION=int8)
    # a row may carry its own LoRA adapter (``Request.adapter``): the layer calls the model once per row
    row_adapters: bool = False
    # rows run the model's own upstream forward: the layer-major streamed pass snapshots checkpoints inline, draft coverage is counted
    upstream_rows: bool = False
    # with the split plan installed, a prompt cut anywhere on the 64 grid gives the same bits
    exact_cuts: bool = False


@dataclass
class Drafters:
    """The drafter objects of one driver: a row head, a DFlash batch, and the default drafts per round."""

    head: Any
    dflash: Any
    max_draft: int
    # widest prompt-copy run the layer's verify is certified bit-equal to plain decode for (0: no copy windows)
    copy_depth: int = 0
    # drafts per round a lone decoding row may take beyond ``max_draft`` (0: none). The layer declares the widest window whose
    # extra rows cost less than they land when one row decodes; with several rows the packed window grows with the row count,
    # so the default width stays. An explicit YUNSHU_MTP_BLOCK_SIZE overrides it.
    solo_draft: int = 0


class ModelLayer(Protocol):
    """A model family's forward on the round driver; an instance is bound to one language model."""

    name: str
    caps: LayerCaps

    def new_cache(self) -> list:
        """One row's own prompt cache."""
        ...

    def logits(self, hidden: mx.array) -> mx.array:
        """Logits of hidden rows ``[R, D]`` (generic: the rows already are logits)."""
        ...

    def drafters(
        self,
        model: Any,
        *,
        drafter: Any,
        dflash_drafter: Any,
        plain_verify: bool,
        kv_format: str,
    ) -> Drafters:
        """The layer's head and DFlash batch for these drafter arguments, with its default draft width."""
        ...

    def decode_set(self, kv_format: str, dflash: Any = None) -> Any:
        """The batch rows join: the DFlash batch when there is one, else the layer's own decode set."""
        ...

    def admit(self, row: Any, req: Any) -> None:
        """Per-row layer state, set in ``RoundDriver.add`` before the APC restore."""
        ...

    def span_end(
        self,
        row: Any,
        start: int,
        budget: int,
        *,
        atom: Callable[[int], int],
        scoring: bool = False,
    ) -> int:
        """End of the prompt segment that starts at ``start`` (the layer's own plan)."""
        ...

    def begin_step(self, model: Any, drafted: bool) -> None:
        """Per-step reset before a step runs (packed + DFlash drafter: the mRoPE state)."""
        ...

    def ple_prefetch(self, lm: Any) -> Any:
        """The PLE-row prefetcher a prefill step reads from (Flash-Next, SSD table) or None."""
        ...

    def clear_verify_state(self) -> None:
        """Drop what the layer's verify kernels keep per forward (called after every driver step)."""
        ...

    def verify_path(self) -> str | None:
        """The verify dispatch path this layer's kernels run for a multi-row step (``"batched"`` /
        ``"per_row"``), or None when the family has no gated verify dispatch. The driver tags each
        step's cost observation with it and prices the next allocation from the matching curve, so a
        declined regime is priced from its own measured steps (SPEC-27 lead review 12-15)."""
        ...

    def apc_suffix(self) -> str:
        """Extra APC arithmetic key of this layer (generic: the resume-rope and jump-forward namespaces)."""
        ...

    def decode_caches(self, driver: Any, row: Any) -> list | None:
        """A finished row's target caches plus its head cache (the drafting salt's layout), or None."""
        ...

    def prefill(
        self,
        row: Any,
        seg: Any,
        start: int,
        end: int,
        *,
        capture_ids: Any = (),
        captured: list | None = None,
    ) -> mx.array | None:
        """One prompt span of ``row`` on its caches: hidden rows (one per token) or, generic, the logits of
        the prompt-ending span (None otherwise)."""
        ...


class _LayerBase:
    """What every layer shares: the bound language model and the no-op hooks (a layer overrides what it uses)."""

    # the prompt span plan (``blocks/span.py``): True merges atoms into split-invariant runs; ``scoring_span``
    # caps a span that scores prompt logprobs (None: the layer does not score)
    aligned_spans: ClassVar[bool] = False
    inline_tail: ClassVar[bool] = False
    scoring_span: ClassVar[int | None] = None

    def __init__(self, lm: Any) -> None:
        self.lm = lm

    def span_end(
        self,
        row: Any,
        start: int,
        budget: int,
        *,
        atom: Callable[[int], int],
        scoring: bool = False,
    ) -> int:
        end = span.span_end(row, start, budget, atom, aligned=self.aligned_spans)
        if scoring and self.scoring_span is not None:
            end = min(end, start + self.scoring_span)
        return end

    def new_cache(self) -> list:
        from mlx_vlm.models.cache import make_prompt_cache

        # driver.py:585 (_new_cache): the model's own, else one KVCache per layer
        return cast(list, make_prompt_cache(self.lm))

    def admit(self, row: Any, req: Any) -> None:
        return None  # no per-row layer state

    def begin_step(self, model: Any, drafted: bool) -> None:
        return None  # no per-step state across steps

    def ple_prefetch(self, lm: Any) -> Any:
        return None

    def clear_verify_state(self) -> None:
        """Drop what the layer's verify kernels keep per forward (default: nothing)."""
        return None

    def verify_path(self) -> str | None:
        return None  # no gated verify dispatch: one step-cost curve

    def apc_suffix(self) -> str:
        return ""

    def decode_caches(self, driver: Any, row: Any) -> list | None:
        return None  # no head cache beside the target's

    def apc_view(self, cache: list) -> list:
        return cache  # what an APC snapshot sees of a row's cache


def language_model(model: Any) -> Any:
    """The language model a round driver binds its layer to (the wrapper's ``language_model`` when present)."""
    return model.language_model if hasattr(model, "language_model") else model


def build_layer(model: Any, name: str | None = None, **kw: Any) -> ComposedLayer:
    """A ``ComposedLayer`` bound to ``model``'s language model: the adapter called ``name``, else the first
    adapter (selection order) whose probe claims it. ``kw`` goes to the adapter's ``init``."""
    from ..arch import registry
    from .composed import ComposedLayer  # lazy: composed imports this module

    lm = language_model(model)
    adapter = registry.adapter(name) if name else registry.select_adapter(lm)
    return ComposedLayer(adapter, lm, **kw)
