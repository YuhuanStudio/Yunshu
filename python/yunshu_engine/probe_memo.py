"""The memory probe's result, remembered: a model change costs no probe.

``Engine._build_memory_gate`` measures a model's cache bytes per token and prefill workspace by running prefills on it
(seconds for a 27B, growing with the model). The result depends on the checkpoint, the engine's version, the device and
MLX (``gpu_probe`` keys every entry on those) and on what the prefill runs: the layer kind, its chunk, the KV format,
the streamed share of the experts, the machine's memory and the engine's settings. All of it is in the name, so an
entry that cannot be right is not found."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from . import settings
from .apc.fingerprint import checkpoint_fingerprint
from .version import yunshu_version

#: raise it when the prefill the probe runs changes within one release (the version alone does not say)
PREFILL_REVISION = 2
_LIMIT = 1 << 42  # no figure of a probe is this large

#: the settings whose values can change what a prefill needs; anything else (ports, paths, keys) is left out
_CATEGORIES = frozenset(
    {"model", "engine", "memory", "cache", "kernels", "text-engine", "speculative"}
)


def _settings_in_force() -> dict[str, str]:
    """Every setting a user gave that can touch the prefill (the defaults are the engine version's)."""
    return {
        name: str(settings.get(name))
        for name, s in sorted(settings.REGISTRY.items())
        if s.category in _CATEGORIES
        and not any(w in name for w in ("TOKEN_", "_TOKEN", "SECRET", "_KEY"))
        and settings.is_set(name)
    }


def name(model_path: str, **limits: Any) -> str:
    """The cache name for this checkpoint under ``limits`` and the settings in force."""
    held = json.dumps([limits, _settings_in_force()], sort_keys=True, default=str)
    digest = hashlib.sha256(held.encode()).hexdigest()[:16]
    return f"mem_probe|{checkpoint_fingerprint(model_path)}|{yunshu_version()}|r{PREFILL_REVISION}|{digest}"


def recall(key: str) -> tuple[tuple[int, int, int], tuple[int, int], int] | None:
    """``(cache cost, workspace, cache bytes held at any length)`` remembered for ``key``, else None. A figure is
    used only when it was measured twice (the larger of the two is kept) and is possible."""
    entry = _entry(key)
    return None if entry is None or entry[3] < 2 else entry[:3]


def _entry(key: str) -> tuple[tuple[int, int, int], tuple[int, int], int, int] | None:
    from .kernels import gpu_probe

    try:
        entry = gpu_probe.recall(key)
        cost = tuple(int(v) for v in entry["cost"])
        workspace = tuple(int(v) for v in entry["workspace"])
        fixed, seen = int(entry["fixed"]), int(entry.get("seen", 1))
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    if len(cost) != 3 or len(workspace) != 2:
        return None
    if not all(0 <= v < _LIMIT for v in (*cost, *workspace, fixed)):
        return None
    if workspace[0] <= 0 or cost[0] <= 0:
        return None
    return cost, workspace, fixed, seen  # type: ignore[return-value]


def store(key: str, cost: Any, workspace: Any) -> None:
    """One clean measurement: kept with any earlier one as the larger figure of each."""
    from .kernels import gpu_probe

    values = [int(v) for v in cost]
    work = [int(v) for v in workspace]
    fixed = int(getattr(cost, "fixed", 0) or 0)
    seen = 1
    if (old := _entry(key)) is not None:
        values = [max(a, b) for a, b in zip(values, old[0], strict=True)]
        work = [max(a, b) for a, b in zip(work, old[1], strict=True)]
        fixed, seen = max(fixed, old[2]), old[3] + 1
    gpu_probe.remember(
        key, {"cost": values, "workspace": work, "fixed": fixed, "seen": seen}
    )
