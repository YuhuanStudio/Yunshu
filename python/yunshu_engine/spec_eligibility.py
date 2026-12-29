"""Names for speculative paths a request cannot use; host-only, without changing its sampler."""

from __future__ import annotations

from typing import Any


def sampler_refusals(params: Any) -> list[str]:
    reasons = []
    if getattr(params, "xtc_probability", 0.0):
        reasons.append("xtc_probability: XTC has no position-keyed speculative draw")
    if getattr(params, "mirostat", 0):
        reasons.append("mirostat: its adaptive sampler advances one token at a time")
    return reasons


def processor_refusal(processors: Any) -> str:
    names = ", ".join(dict.fromkeys(type(p).__name__ for p in processors or ()))
    return f"logits_processors: {names} cannot verify a speculative window"


def add_details(stats: Any, details: list[str]) -> None:
    """Keep admission's original cause when the row is finally built or changes driver."""
    stats.spec_details = list(
        dict.fromkeys([*getattr(stats, "spec_details", ()), *details])
    )
