# Upstream (inspired): incoai/splash (Apache-2.0) runtime/metal/kernels/common/paged_attention_tile.h @ c64a578f
"""The installed flag and the family providers of the batch-invariant verify arithmetic.

Serving decode and verify run the row-invariant lane / window kernels of the round driver
(``blocks.linear`` lane matmul, ``kernels.omlx`` window kernels). What this module keeps live is the
``installed`` flag (``is_installed``: the tree-verify and serial-verify gates read it), the
:class:`Providers` the family registered (``constrained_spec.exact_verify`` reads ``serial_scope``),
and the decode rule that decode takes the same forward as verify (no fused greedy shortcut).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

from . import install_registry

logger = logging.getLogger(__name__)

_STATE: dict = {"installed": False, "providers": None}


@dataclass(frozen=True)
class Providers:
    """What the family supplies (the caller names its family; nothing here imports an arch package):
    ``serial_scope`` a context manager that arms the family's one-row
    (row-exact) verify arithmetic and restores the previous arming on exit (None: the family has no
    separate one-row arming)."""

    serial_scope: Callable[[], AbstractContextManager[None]] | None = None


def is_installed() -> bool:
    return bool(_STATE["installed"])


def install(language_model: Any, *, providers: Providers) -> dict:
    """Register the family's providers and mark the batch-invariant arithmetic installed; the
    returned dict is truthy (``kernels["invariant"]`` is read as a flag by the engine and the spec install)."""
    _STATE["providers"] = providers
    _STATE["installed"] = True
    # decode must take the same forward as verify: no fused greedy shortcut
    language_model.fused_greedy_decode = None
    return {"installed": True}


def uninstall() -> None:
    """Clear the installed flag (the next install registers again)."""
    _STATE["installed"] = False


install_registry.register("kernels.batch_invariant", uninstall, active=is_installed)
