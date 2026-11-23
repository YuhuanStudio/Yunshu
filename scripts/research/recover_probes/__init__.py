"""Registry of RECOVER probes: orphan measurement rows from the paused 11-13 batches (docs/research/recover/PROBES.md).

Each module g<N>_<name>.py defines ``PROBES: list[Probe]``. A probe wraps an EXISTING measurement script (or a knob
A/B of one) with an engagement check, so a run that did not exercise the path fails instead of looking fine.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Probe:
    key: str  # unique, [a-z0-9-]+
    rows: tuple[
        str, ...
    ]  # PROBES.md row ids this answers, e.g. ("prefillk-13", "prefillk-14")
    minutes: int  # gpuq timeout (>= what the wrapped script took before)
    mem_gb: int  # real peak the job needs
    argv: tuple[
        str, ...
    ]  # the wrapped command, run from the repo root; first item python/bash script path
    engage: tuple[
        str, ...
    ]  # regexes that must ALL match the combined output, proving the path engaged
    env: dict[str, str] = field(default_factory=dict)
    note: str = ""


KEY_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def all_probes() -> list[Probe]:
    out: list[Probe] = []
    for mod in pkgutil.iter_modules(__path__):  # type: ignore[name-defined]
        if mod.name.startswith("g"):
            m = importlib.import_module(f"{__name__}.{mod.name}")
            out.extend(getattr(m, "PROBES", []))
    return out
