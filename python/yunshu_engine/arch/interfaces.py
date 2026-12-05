"""Behaviour contracts between an arch's manifest and its ``LoadHooks`` (audit O3).

The manifest says what an architecture supports; the hooks are the code that makes it so. Each rule ties a manifest
feature to the hook that implements it, so a feature declared without its hook (or a hook installed for a feature the
manifest denies) fails ``check`` instead of surfacing as a silent fallback at serving time. Rules are data; a hook counts
as implemented when the arch's ``LoadHooks`` subclass overrides the base method.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .manifest import Feature, LoadHooks, Support


def overrides(hooks: type[LoadHooks], method: str) -> bool:
    """Whether ``hooks`` replaces the base ``LoadHooks.method``."""
    return bool(getattr(hooks, method) != getattr(LoadHooks, method))


def _on(manifest: dict[Feature, Support], *features: Feature) -> bool:
    return any(manifest[f].supported for f in features)


@dataclass(frozen=True)
class Rule:
    id: str
    why: str
    holds: Callable[[dict[Feature, Support], type[LoadHooks]], bool]


RULES: tuple[Rule, ...] = (
    Rule(
        "split-prefill-hook",
        "split_invariant_prefill is supported exactly when the hooks install it (install_split_prefill)",
        lambda m, h: (
            _on(m, Feature.SPLIT_INVARIANT_PREFILL)
            == overrides(h, "install_split_prefill")
        ),
    ),
    Rule(
        "own-forward-serving",
        "own_forward families configure their served kernels through the hooks (configure_serving), and only they do",
        lambda m, h: bool(h.own_forward) == overrides(h, "configure_serving"),
    ),
    Rule(
        "own-forward-driver",
        "an own_forward family tells the engine it serves on the round driver (wants_round_driver)",
        lambda m, h: not h.own_forward or overrides(h, "wants_round_driver"),
    ),
    Rule(
        "verifier-needs-spec",
        "an exact speculative verifier is only meaningful when MTP or DFlash drafting is supported",
        lambda m, h: (
            not overrides(h, "exact_speculative_verifier")
            or _on(m, Feature.SPEC_MTP, Feature.SPEC_DFLASH)
        ),
    ),
    Rule(
        "draft-head-needs-mtp",
        "a retained native draft head (load_draft_head) implies spec_mtp is supported",
        lambda m, h: not overrides(h, "load_draft_head") or _on(m, Feature.SPEC_MTP),
    ),
    Rule(
        "copy-needs-a-drafting-mode",
        "prompt-copy windows replace a drafted window, so copy_draft is supported only with MTP, DFlash or row drafters",
        lambda m, h: (
            not _on(m, Feature.COPY_DRAFT)
            or _on(m, Feature.SPEC_MTP, Feature.SPEC_DFLASH, Feature.SPEC_NGRAM)
        ),
    ),
)


def check(
    name: str, manifest: dict[Feature, Support], hooks: type[LoadHooks]
) -> list[str]:
    """The rules ``name`` breaks, one line each (empty: manifest and hooks agree)."""
    return [f"{name}: {r.id}: {r.why}" for r in RULES if not r.holds(manifest, hooks)]
