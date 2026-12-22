"""One kernel selector: ``select(op, shape, dtype, quant, device) -> (impl, reason)``.

Every kernel's "can I take this call" rule used to be a private predicate (``eligible`` / ``supported`` / ``ready``) with its own cache, and a
decline was invisible unless that exact site recorded it. A rule is now registered here as ``register(op, impl, rule)``; ``select`` tries the impls
of an op in registration order and returns the first whose rule accepts (``reason == ""``), else ``("stock", reason-of-the-last-decline)``. Every
decline is counted (``engagement.cheap``: ``select.decline.<op>.<impl>.<reason>`` -- one unlocked int add, safe on the per-projection hot path), and
a call no impl takes at all is also a ``fallbacks.record`` (``select_<op>``), which feeds ``/monitoring/kernel-fallbacks``.

A rule is ``rule(shape, dtype, quant, device, **extra) -> str | None``: ``None`` accepts, a short constant reason declines (constants only: the
reason is part of a counter name, so a number in it would be unbounded). ``device`` is a ``frozenset`` of capability names the caller derives from the
process state (``"nax"`` when the NAX prefill kernels are enabled); a rule that needs a capability declines with ``"no-<cap>"``.

This module imports no MLX: the rules are pure functions of their arguments.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .. import engagement, fallbacks

Rule = Callable[..., "str | None"]

_RULES: dict[str, list[tuple[str, Rule]]] = {}
# (op, impl) -> rule: ``accepts`` runs per projection per step, so no list scan
_INDEX: dict[tuple[str, str], Rule] = {}
_CELLS: dict[tuple[str, str, str], list[int]] = {}


def register(op: str, impl: str, rule: Rule) -> Rule:
    """Add ``impl`` to ``op`` (after the impls already there: registration order is preference order). Re-registering an impl replaces its rule."""
    _INDEX[(op, impl)] = rule
    impls = _RULES.setdefault(op, [])
    for i, (name, _) in enumerate(impls):
        if name == impl:
            impls[i] = (impl, rule)
            return rule
    impls.append((impl, rule))
    return rule


def impls(op: str) -> tuple[str, ...]:
    return tuple(name for name, _ in _RULES.get(op, ()))


def count_decline(op: str, impl: str, reason: str) -> None:
    """One declined call (constant reasons only); for a kernel that does not register a rule too."""
    cell = _CELLS.get((op, impl, reason))
    if cell is None:
        cell = _CELLS[(op, impl, reason)] = engagement.cheap(
            f"select.decline.{op}.{impl}.{reason}"
        )
    cell[0] += 1


def select(
    op: str,
    shape: tuple,
    dtype: Any,
    quant: Any,
    device: frozenset = frozenset(),
    **extra: Any,
) -> tuple[str, str]:
    """The impl of ``op`` for this call and why: ``(impl, "")`` when one accepts, else ``("stock", <last decline reason>)``."""
    reason = "no-impl"
    for impl, rule in _RULES.get(op, ()):
        why = rule(shape, dtype, quant, device, **extra)
        if why is None:
            return impl, ""
        count_decline(op, impl, why)
        reason = why
    fallbacks.record(
        f"select_{op}", lambda: f"shape={shape} dtype={dtype} quant={quant}: {reason}"
    )
    return "stock", reason


def accepts(
    op: str,
    impl: str,
    shape: tuple,
    dtype: Any,
    quant: Any,
    device: frozenset = frozenset(),
    **extra: Any,
) -> bool:
    """Whether ``impl`` of ``op`` takes this call: the boolean the old private ``eligible`` returned. A decline is counted; it is not a fallback (the
    caller orders several impls and routes on)."""
    rule = _INDEX.get((op, impl))
    # a rule registers when its module imports: an unregistered question is a counted decline, never a silent one
    if rule is None:
        count_decline(op, impl, "unregistered")
        return False
    why = rule(shape, dtype, quant, device, **extra)
    if why is None:
        return True
    count_decline(op, impl, why)
    return False


def declines() -> dict[tuple[str, str, str], int]:
    """Every counted decline so far: ``{(op, impl, reason): count}`` (the registry's one report; also visible as ``select.decline.*`` engagement counters)."""
    return {key: cell[0] for key, cell in _CELLS.items() if cell[0]}
