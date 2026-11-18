"""Model layers of the round driver (M1): one object per model family, bound to one language model.

``RoundDriver`` takes a layer (``layer=``) and asks it for its drafters (head, DFlash batch, default draft
width) and its decode set (the batch rows join). The layer objects delegate to the functions the driver used
before, so the arithmetic and the construction order are unchanged.

The engine passes the layer (``vlm_engine``, ``vlm_batch_runner``); without one the driver takes Flash-Next
when ``flashnext.is_flash_next`` holds, else packed. ``LayerRegistry.select`` is not the engine's selector: the
engine's rule is wider (``vlm_engine._round_driver_wanted``: spec family, lane self-test).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, cast

import mlx.core as mx

from yunshu_engine.arch.qwen4 import flashnext
from yunshu_engine.arch.qwen35 import forward
from yunshu_engine.round_driver import generic

from ..arch import registry as arch_registry
from ..arch.manifest import caps_view
from ..blocks import span
from .batch import MAX_WINDOW, DecodeBatch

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


@dataclass
class Drafters:
    """The drafter objects of one driver: a row head, a DFlash batch, and the default drafts per round."""

    head: Any
    dflash: Any
    max_draft: int


class ModelLayer(Protocol):
    """A model family's forward on the round driver; an instance is bound to one language model."""

    name: ClassVar[str]
    caps: ClassVar[LayerCaps]

    @classmethod
    def supports(cls, lm: Any) -> bool:
        """True when this layer serves the language model ``lm``."""
        ...

    def __init__(self, lm: Any) -> None: ...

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

    def __init__(self, lm: Any) -> None:
        self.lm = lm

    def new_cache(self) -> list:
        return cast(list, self.lm.make_cache())  # driver.py:585 (_new_cache)

    def admit(self, row: Any, req: Any) -> None:
        return None  # no per-row layer state

    def begin_step(self, model: Any, drafted: bool) -> None:
        return None  # no per-step state across steps

    def ple_prefetch(self, lm: Any) -> Any:
        return None

    def apc_suffix(self) -> str:
        return ""

    def decode_caches(self, driver: Any, row: Any) -> list | None:
        return None  # no head cache beside the target's

    def apc_view(self, cache: list) -> list:
        return cache  # what an APC snapshot sees of a row's cache


class PackedLayer(_LayerBase):
    """Qwen3.5 family (dense and MoE): ``forward.py`` packed rows, ``DecodeBatch`` slot buffers."""

    name = "qwen3_5"
    caps = LayerCaps(**caps_view(arch_registry.load("qwen35").MANIFEST))

    @classmethod
    def supports(cls, lm: Any) -> bool:
        # structural only (dense SwiGLU / Qwen3.5-MoE MLPs); the engine adds the spec family and the lane self-test
        return forward.supports(lm)

    def logits(self, hidden: mx.array) -> mx.array:
        return forward.logits(self.lm, hidden)  # driver.py:576-581

    def drafters(
        self,
        model: Any,
        *,
        drafter: Any,
        dflash_drafter: Any,
        plain_verify: bool,
        kv_format: str,
    ) -> Drafters:
        from yunshu_engine.arch.qwen35.mtp import MTPHead

        head = MTPHead(drafter, self.lm, self.logits) if drafter is not None else None
        dflash = None
        if dflash_drafter is not None or (plain_verify and drafter is None):
            from yunshu_engine.arch.qwen35 import tree_verify
            from yunshu_engine.arch.qwen35.dflash import DFlashBatch

            if kv_format == "int8":
                from ..kernels import int8_tile

                int8_tile.install()
                # fail loudly at load: no int8 tree-attention kernel installed means no int8 serve
                # (the in-graph reference is test-only and never a fallback)
                tree_verify.require_int8_kernels()
            dflash = DFlashBatch(model, dflash_drafter, kv_format)
        # MAX_DECODE_TOKENS - 1 (driver.py:71)
        return Drafters(head, dflash, MAX_WINDOW - 1)

    def decode_set(self, kv_format: str, dflash: Any = None) -> Any:
        verifier = (
            arch_registry.load("qwen35").LOAD_HOOKS().exact_speculative_verifier()
        )
        return (
            dflash if dflash is not None else DecodeBatch(self.lm, kv_format, verifier)
        )

    def begin_step(self, model: Any, drafted: bool) -> None:
        if drafted:
            from ..mrope import clear_rope_state

            clear_rope_state(model)

    def cut(self, row: Any, start: int, atom: Callable[[int], int]) -> int:
        return span.aligned_cut(row, start, atom)

    def span_end(
        self,
        row: Any,
        start: int,
        budget: int,
        *,
        atom: Callable[[int], int],
        scoring: bool = False,
    ) -> int:
        """Split-invariant prefill (nax matmul, BQ32 attention, chunked GDN): atoms merge into one segment
        (``blocks/span.py``), so the segment size never changes a prompt's output. ``scoring`` is generic-only."""
        return span.aligned_run(row, start, budget, atom)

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
        return cast(
            mx.array | None,
            forward.lane_forward(
                self.lm, seg, capture_ids=capture_ids, captured=captured
            ),
        )


def language_model(model: Any) -> Any:
    """The language model a round driver binds its layer to (the wrapper's ``language_model`` when present)."""
    return model.language_model if hasattr(model, "language_model") else model


class FlashNextLayer(_LayerBase):
    """Flash-Next (Qwen4): ``flashnext.py`` HC/QSA/GDN/MoE forward, ``FlashNextBatch``."""

    name = "flash_next"
    caps = LayerCaps(**caps_view(arch_registry.load("qwen4").MANIFEST))

    @classmethod
    def supports(cls, lm: Any) -> bool:
        return flashnext.is_flash_next(lm)  # driver.py:466

    def logits(self, hidden: mx.array) -> mx.array:
        return flashnext.logits(self.lm, hidden)  # driver.py:576-581

    def drafters(
        self,
        model: Any,
        *,
        drafter: Any,
        dflash_drafter: Any,
        plain_verify: bool,
        kv_format: str,
    ) -> Drafters:
        from yunshu_engine.arch.qwen4.flashnext_dflash import FlashNextDFlash

        head = (
            flashnext.FlashNextHead(drafter, self.lm, self.logits)
            if drafter is not None
            else None
        )
        dflash = (
            FlashNextDFlash(model, dflash_drafter, kv_format)
            if dflash_drafter is not None
            else None
        )
        return Drafters(head, dflash, flashnext.MAX_CHAIN - 1)

    def decode_set(self, kv_format: str, dflash: Any = None) -> Any:
        return (
            dflash
            if dflash is not None
            else flashnext.FlashNextBatch(self.lm, kv_format)
        )

    def span_end(
        self,
        row: Any,
        start: int,
        budget: int,
        *,
        atom: Callable[[int], int],
        scoring: bool = False,
    ) -> int:
        return span.grid_cut(row, start, atom)  # one span per grid cell, no run merge

    def decode_caches(self, driver: Any, row: Any) -> list | None:
        return flashnext.decode_caches(driver, row)

    def ple_prefetch(self, lm: Any) -> Any:
        # Flash-Next spans read their PLE rows from SSD on a background thread (None when in memory)
        from yunshu_engine.arch.qwen4 import ple_prefetch

        return ple_prefetch.attach(lm)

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
        return flashnext.prefill(
            self.lm, seg, capture_ids=capture_ids, captured=captured
        )


class GenericLayer(_LayerBase):
    """Every other mlx-vlm family: the model's own upstream forward per row, no drafter (``generic.py``)."""

    name = "generic"
    caps = LayerCaps(**caps_view(arch_registry.load("generic").MANIFEST))

    def __init__(
        self,
        lm: Any,
        model_type: str | None = None,
        prefill_only_room: Callable[[int], int | None] | None = None,
    ) -> None:
        super().__init__(lm)
        if model_type is None:
            cfg = getattr(lm, "config", None) or getattr(lm, "args", None)
            model_type = getattr(cfg, "model_type", None)
        declared = arch_registry.declaration("PREFILL_ONLY_CACHES", model_type)
        self.prefill_only: generic.PrefillOnly | None = (
            generic.PrefillOnly(
                tuple(getattr(declared, "slots", ())), prefill_only_room
            )
            if declared is not None and getattr(declared, "slots", ())
            else None
        )

    @classmethod
    def supports(cls, lm: Any) -> bool:
        # the fallback: the driver's generic arm is "neither Flash-Next nor packed" (engine: vlm_engine.py:2570)
        return True

    def new_cache(self) -> list:
        return generic.new_cache(self.lm)  # driver.py:585 (_new_cache)

    def logits(self, hidden: mx.array) -> mx.array:
        return hidden  # driver.py:576-581 (identity)

    def drafters(
        self,
        model: Any,
        *,
        drafter: Any,
        dflash_drafter: Any,
        plain_verify: bool,
        kv_format: str,
    ) -> Drafters:
        if (
            drafter is not None
            or dflash_drafter is not None
            or flashnext.is_flash_next(self.lm)
        ):
            raise ValueError(
                "round driver: the generic layer takes no drafter and no Flash-Next model"
            )
        return Drafters(None, None, 0)

    def decode_set(self, kv_format: str, dflash: Any = None) -> Any:
        return generic.GenericBatch(self.lm, kv_format)

    def admit(self, row: Any, req: Any) -> None:
        if req.prompt_kwargs is None:
            raise ValueError("generic round driver row: prompt_kwargs are required")
        row.features = generic.PromptFeatures(req.prompt_kwargs, len(req.ids))
        row.state = generic.RowState()

    def span_end(
        self,
        row: Any,
        start: int,
        budget: int,
        *,
        atom: Callable[[int], int],
        scoring: bool = False,
    ) -> int:
        end = span.grid_cut(row, start, atom)
        if scoring:
            end = min(end, start + SCORING_SPAN)
        return end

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
        # the model's own call: logits only for the span that ends the prompt
        return generic.prefill(self.lm, row, start, end, self.prefill_only)

    def apc_view(self, cache: list) -> list:
        # the prefill-only slots stay out of snapshots (a restore re-expands from the compact cache)
        only = self.prefill_only
        return generic.apc_view(cache, only.slots) if only is not None else cache

    def apc_suffix(self) -> str:
        # Older generic reply checkpoints may contain suffix K rotated from zero after APC restore; never
        # reuse them after the fix. Upstream T>1 decode rounds differently: jump-forward gets its own key.
        from .. import settings

        suffix = ":resume-rope-v2"
        if settings.get("YUNSHU_JUMP_FORWARD"):
            suffix += ":jump-forward"
        return suffix


class DenseLayer(GenericLayer):
    """Dense attention + SwiGLU families with quantized projections (Qwen2.5, Llama; ``dense.supports``): the generic
    layer's prefill, APC and row state, but the decoding rows run ONE forward on ragged slot KV with row-exact
    projections (``dense.DenseBatch``) instead of one model call per row."""

    name = "dense"
    # rows leave their own caches in the slot buffers: n-gram windows run there (a rejected tail is cut by the key count)
    caps = LayerCaps(**caps_view(arch_registry.load("dense").MANIFEST))

    @classmethod
    def supports(cls, lm: Any) -> bool:
        from . import dense

        return dense.supports(lm) and dense.rows_exact(lm)

    def decode_set(self, kv_format: str, dflash: Any = None) -> Any:
        from . import dense

        return dense.DenseBatch(self.lm, kv_format)


class LayerRegistry:
    """Layers in selection order: the first whose ``supports`` holds serves the model."""

    layers: tuple[type[Any], ...] = (
        FlashNextLayer,
        PackedLayer,
        DenseLayer,
        GenericLayer,
    )

    def select(self, model: Any) -> Any:
        # the driver's own rule for the language model (driver.py: ``model.language_model`` if present)
        lm = model.language_model if hasattr(model, "language_model") else model
        for cls in self.layers:
            if cls.supports(lm):
                return cls(lm)
        raise RuntimeError(
            "no round-driver layer supports this model"
        )  # unreachable: GenericLayer


REGISTRY = LayerRegistry()


# The layers a round driver built without one tries, in this order, before the packed fallback. Named here so the
# choice never depends on the position of a layer in ``LayerRegistry.layers`` (dense and generic models keep the
# packed default, as the driver always did; ``REGISTRY.select`` would move them).
DEFAULT_LAYERS: tuple[type[Any], ...] = (FlashNextLayer,)


def default_layer(lm: Any) -> Any:
    """The layer a round driver takes when none is passed: the first of ``DEFAULT_LAYERS`` that supports the model,
    else packed."""
    for cls in DEFAULT_LAYERS:
        if cls.supports(lm):
            return cls(lm)
    return PackedLayer(lm)
