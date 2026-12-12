"""Where a non-LLM engine's work runs: the shared MLX thread (GPU) or a dedicated worker (ANE / CPU).

Every ``ModalityEngine`` already sends all of its work through one attribute, ``self._executor``. This module
decides which executor that is, from one declaration per engine and one user setting:

* an engine declares ``modality`` (``ocr``, ``asr``, ``tts``, ``embedding``, ``rerank``, ``image``) and
  ``supported_devices`` (always contains ``gpu``; an engine adds ``ane`` / ``cpu`` only when it has a backend that
  is not MLX, for example Apple Vision or Core ML);
* ``YUNSHU_AUX_PLACEMENT`` (``modality=device,...``) asks for a device per modality.

``gpu`` is the one MLX executor. ``ane`` and ``cpu`` each get one dedicated worker thread, so their work never
queues on the MLX thread and never delays a decode round. MLX itself is never run on those workers: a second
thread running MLX breaks the single-Metal-thread rule, so an engine whose only backend is MLX stays on ``gpu``.

A request the engine cannot honour is answered with a typed reason, logged once as ``aux_placement ...``
and visible on ``engine.placement``; it is never a silent fallback.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

logger = logging.getLogger(__name__)

DEVICES = ("gpu", "ane", "cpu")
MODALITIES = ("ocr", "asr", "tts", "embedding", "rerank", "image")

# Typed reasons (stable strings: the log line, the engagement line and the tests use them).
REASON_UNSUPPORTED = "engine_has_no_{device}_backend"
REASON_BAD_DEVICE = "unknown_device"
REASON_BAD_MODALITY = "unknown_modality"


@dataclass(frozen=True)
class Placement:
    """The outcome for one engine: where it runs and why (``requested`` differs from ``device`` only with a reason)."""

    modality: str
    device: str
    requested: str
    reason: str = ""

    @property
    def honoured(self) -> bool:
        return self.device == self.requested

    def engagement(self) -> str:
        line = f"aux_placement modality={self.modality} device={self.device}"
        if not self.honoured:
            line += f" requested={self.requested} unavailable={self.reason}"
        return line


class PlacementSyntaxError(ValueError):
    """``YUNSHU_AUX_PLACEMENT`` is not ``modality=device[,modality=device...]``."""


def parse_placement(text: str | None) -> dict[str, str]:
    """``"ocr=ane,embedding=cpu"`` -> ``{"ocr": "ane", "embedding": "cpu"}``; empty -> ``{}``.

    A bad modality or device raises (a typo in a setting must be loud, not a silent GPU run)."""
    out: dict[str, str] = {}
    for part in (text or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        key, sep, value = part.partition("=")
        key, value = key.strip().lower(), value.strip().lower()
        if not sep or not key or not value:
            raise PlacementSyntaxError(f"expected modality=device, got {part!r}")
        if key not in MODALITIES:
            raise PlacementSyntaxError(
                f"{REASON_BAD_MODALITY}: {key!r} (known: {', '.join(MODALITIES)})"
            )
        if value not in DEVICES:
            raise PlacementSyntaxError(
                f"{REASON_BAD_DEVICE}: {value!r} (known: {', '.join(DEVICES)})"
            )
        out[key] = value
    return out


def resolve(
    modality: str, supported: tuple[str, ...], requested: Mapping[str, str]
) -> Placement:
    """The placement of one engine: the requested device when the engine has a backend for it, else ``gpu`` with a reason."""
    want = requested.get(modality, "gpu")
    if want in supported:
        return Placement(modality, want, want)
    return Placement(modality, "gpu", want, REASON_UNSUPPORTED.format(device=want))


_workers: dict[str, ThreadPoolExecutor] = {}
_workers_lock = threading.Lock()
_logged: set[tuple[str, str, str]] = set()


def worker_executor(device: str) -> ThreadPoolExecutor:
    """The dedicated single-thread worker of an off-GPU device (lazy, one per device, never the MLX thread)."""
    if device not in ("ane", "cpu"):
        raise ValueError(f"no dedicated worker for device {device!r}")
    with _workers_lock:
        pool = _workers.get(device)
        if pool is None or getattr(pool, "_shutdown", False):
            pool = _workers[device] = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=f"aux-{device}"
            )
        return pool


def executor_for(device: str) -> ThreadPoolExecutor:
    """``gpu`` -> the one MLX executor; ``ane`` / ``cpu`` -> that device's dedicated worker."""
    if device == "gpu":
        from .mlx_executor import get_mlx_executor

        return get_mlx_executor()
    return worker_executor(device)


def shutdown_workers(wait: bool = True) -> None:
    """Stop the dedicated workers (process shutdown, tests)."""
    with _workers_lock:
        pools = list(_workers.values())
        _workers.clear()
    for pool in pools:
        pool.shutdown(wait=wait)


def log_placement(placement: Placement) -> None:
    """The engagement line, once per distinct outcome: INFO when honoured, WARNING with the typed reason when not."""
    key = (placement.modality, placement.device, placement.reason)
    if key in _logged:
        return
    _logged.add(key)
    if placement.honoured:
        logger.info(placement.engagement())
    else:
        logger.warning(placement.engagement())
