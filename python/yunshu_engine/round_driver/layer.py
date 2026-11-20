"""Model layers of the round driver (M1): one object per model family, bound to one language model.

``RoundDriver`` takes a layer (``layer=``) and asks it for its drafters (head, DFlash batch, default draft
width) and its decode set (the batch rows join). The layer objects delegate to the functions the driver used
before, so the arithmetic and the construction order are unchanged.

The engine passes the layer (``vlm_engine``, ``vlm_batch_runner``); without one the driver takes Flash-Next
when the formats table ``layers`` default layer supports the model, else the fallback layer. ``LayerRegistry.select`` is not the engine's selector: the
engine's rule is wider (``vlm_engine._round_driver_wanted``: spec family, lane self-test).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, cast

import mlx.core as mx

from yunshu_engine.round_driver import generic

from ..arch import registry as arch_registry
from ..arch.manifest import caps_view
from ..blocks import span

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

    def clear_verify_state(self) -> None:
        """Drop what the layer's verify kernels keep per forward (called after every driver step)."""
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
        return cast(list, self.lm.make_cache())  # driver.py:585 (_new_cache)

    def admit(self, row: Any, req: Any) -> None:
        return None  # no per-row layer state

    def begin_step(self, model: Any, drafted: bool) -> None:
        return None  # no per-step state across steps

    def ple_prefetch(self, lm: Any) -> Any:
        return None

    def clear_verify_state(self) -> None:
        """Drop what the layer's verify kernels keep per forward (default: nothing)."""
        return None

    def apc_suffix(self) -> str:
        return ""

    def decode_caches(self, driver: Any, row: Any) -> list | None:
        return None  # no head cache beside the target's

    def apc_view(self, cache: list) -> list:
        return cache  # what an APC snapshot sees of a row's cache




def language_model(model: Any) -> Any:
    """The language model a round driver binds its layer to (the wrapper's ``language_model`` when present)."""
    return model.language_model if hasattr(model, "language_model") else model




class GenericLayer(_LayerBase):
    """Every other mlx-vlm family: the model's own upstream forward per row, no drafter (``generic.py``)."""

    name = "generic"
    caps = LayerCaps(**caps_view(arch_registry.load("generic").MANIFEST))
    scoring_span = SCORING_SPAN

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
            or any(cls.supports(self.lm) for cls in _layer_classes("default"))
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

    @property
    def layers(self) -> tuple[type[Any], ...]:
        return _layer_classes("order")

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


def _layer_classes(key: str) -> tuple[type[Any], ...]:
    """The layer classes the formats table ``layers`` lists under ``key`` ((module, class) pairs), in order."""
    from ..arch import formats

    return tuple(
        getattr(importlib.import_module(module), name)
        for module, name in formats.table("layers")[key]
    )


# The layers a round driver built without one tries, in the table's ``default`` order, before the ``fallback`` layer
# (dense and generic models keep the packed default, as the driver always did; ``REGISTRY.select`` would move them).
def default_layer(lm: Any) -> Any:
    """The layer a round driver takes when none is passed: the first of the table's default layers that supports the
    model, else the table's fallback layer."""
    for cls in _layer_classes("default"):
        if cls.supports(lm):
            return cls(lm)
    return _layer_classes("fallback")[0](lm)
