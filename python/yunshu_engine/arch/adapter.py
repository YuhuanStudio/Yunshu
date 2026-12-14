"""Family adapters: the data a model family contributes to the round driver's layer (MODM M-1, DESIGN section 1).

Frozen data only; no mlx import at module level. ``round_driver/composed.py::ComposedLayer`` runs these stages.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, kw_only=True)
class Stages:
    """The stage callables of one family; each takes the layer first. ``None`` = the ``_LayerBase`` default."""

    decode_set: Callable[..., Any]
    prefill: Callable[..., Any]
    new_cache: Callable[..., Any] | None = None
    logits: Callable[..., Any] | None = None  # None = identity
    drafters: Callable[..., Any] | None = None
    admit: Callable[..., Any] | None = None
    begin_step: Callable[..., Any] | None = None
    ple_prefetch: Callable[..., Any] | None = None
    clear_verify_state: Callable[..., Any] | None = None
    # the verify dispatch path this family's kernels run ("batched" / "per_row"), or None when the
    # family has no gated verify dispatch: the driver tags step-cost observations with it and
    # prices allocations from the matching curve (SPEC-27 lead review 12-15)
    verify_path: Callable[..., Any] | None = None
    apc_suffix: Callable[..., Any] | None = None
    decode_caches: Callable[..., Any] | None = None
    apc_view: Callable[..., Any] | None = None


@dataclass(frozen=True)
class FamilyAdapter:
    """One model family as data: its name, the arch package that gives its caps, its probe and its stages."""

    name: str
    arch: str  # arch package whose MANIFEST gives the caps: caps_view(load(arch).MANIFEST)
    probe: Callable[
        [Any], Any
    ]  # structural claim (a bool: the family's own class / module test, never model_type); the per-layer LayerPlan is built by plan_build
    stages: Stages
    init: Callable[[Any, dict], None] | None = (
        None  # runs once per layer, builds layer.state
    )
    aligned_spans: bool = False
    # the prompt's last checkpoint is captured inside the final span (no tail pass): the family's recurrent and window state can be read
    # at an interior position (``blocks/span.rewind_scope``)
    inline_tail: bool = False
    # why a family cannot (empty when ``inline_tail``): every adapter either captures inline or says why not
    inline_tail_why: str = ""
    scoring_span: int | None = None
    binds: frozenset[tuple[str, str]] = (
        frozenset()
    )  # (block, kind) pairs this family's forward runs as plan-bound blocks
    exclusive: bool = (
        False  # refuses a model another adapter claims (today: Flash-Next)
    )
    serves: Mapping[tuple[str, str], str] = field(
        default_factory=dict
    )  # (block, kind) -> what runs it when no plan-bound block does: the family's own forward through shared kernel installs

    @property
    def caps(self) -> Any:
        """The layer's ``LayerCaps``, computed on first use and cached on this instance."""
        cached = self.__dict__.get("_caps")
        if cached is None:
            from ..round_driver.layer import LayerCaps
            from .manifest import caps_view
            from .registry import load

            cached = LayerCaps(**caps_view(load(self.arch).MANIFEST))
            object.__setattr__(self, "_caps", cached)
        return cached
