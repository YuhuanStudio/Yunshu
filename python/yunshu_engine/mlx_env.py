"""MLX process environment a model load may set: one place, from a registered setting and the family's declared value.

MLX reads ``MLX_MAX_OPS_PER_BUFFER`` once, before the first GPU op, so the value only takes effect for the first model a
process loads; a later load asking for another value is told so instead of silently getting the first one.
"""

from __future__ import annotations

import logging
import os

from . import settings

logger = logging.getLogger(__name__)
_VAR = "MLX_MAX_OPS_PER_BUFFER"
_applied: list[
    str
] = []  # the value this process set (one entry once a load applied it)


def apply_ops_cap(family_default: int | None) -> str | None:
    """Set the Metal command-buffer op cap: ``YUNSHU_MLX_MAX_OPS_PER_BUFFER`` if set, else ``MLX_MAX_OPS_PER_BUFFER``
    from the environment (the operator's own), else the loading family's declared default (None: MLX's own).
    Returns the value now in force for the process, None when MLX's default holds."""
    wanted = settings.get("YUNSHU_MLX_MAX_OPS_PER_BUFFER")
    if wanted is None and _VAR not in os.environ and family_default is not None:
        wanted = family_default
    if wanted is None:
        return os.environ.get(_VAR)
    value = str(int(wanted))
    if _applied and _applied[0] != value:
        logger.warning(
            "%s=%s asked for by this model, but this process already runs with %s (MLX reads it once, "
            "before the first GPU op)",
            _VAR,
            value,
            _applied[0],
        )
        return _applied[0]
    os.environ[_VAR] = value
    if not _applied:
        _applied.append(value)
    return value


_WATCHDOG_VAR = "AGX_RELAX_CDM_CTXSTORE_TIMEOUT"


def relax_gpu_watchdog() -> str:
    """Keep macOS from ending long GPU work with the interactivity watchdog.

    macOS stops a process's GPU work when it keeps the GPU from the window
    server too long: most cold 128K prompts on an M2 Pro died with
    kIOGPUCommandBufferCallbackErrorImpactingInteractivity (0xe), command
    buffers of 0.8 s and of 11 s alike (kapitsa #1194, measured headless — on
    a Mac driving a display a long prompt may stall the display for a while
    instead). The AGX driver reads this variable when it opens the device, so
    it must be set before the first Metal call; a value the operator set — 0
    included — is kept (setenv overwrite=0 semantics, as kapitsa and llama.cpp
    do: ggml-org/llama.cpp#22216). Returns the value in force.
    """
    if _WATCHDOG_VAR not in os.environ:
        os.environ[_WATCHDOG_VAR] = "1"
        logger.info(
            "%s=1 set before the first Metal call (macOS interactivity watchdog; "
            "the operator's own value, 0 included, would have been kept)",
            _WATCHDOG_VAR,
        )
    return os.environ[_WATCHDOG_VAR]


_MB_VAR = "MLX_MAX_MB_PER_BUFFER"
# MLX commits a Metal command buffer once the inputs bound to it pass this many MB (counted per array, whole). A decode step binds
# stacked expert weights of hundreds of MB per MoE layer and 100+ MB heads, so every such op ended a buffer: tens of commits and GPU
# gaps per step. Measured 2026-12-05 (Qwen4-35B-A3B oQ4e, M5 Max, greedy): plain decode +4.8 %, 4-row batch +6.7 %; the same output.
DEFAULT_MB_CAP = 65536
_mb_applied: list[str] = []


def apply_mb_cap() -> str:
    """Set the Metal command-buffer size cap: ``YUNSHU_MLX_MAX_MB_PER_BUFFER`` if set, else the operator's
    ``MLX_MAX_MB_PER_BUFFER``, else ``DEFAULT_MB_CAP``. One value per process (MLX reads it before the first GPU op)."""
    wanted = settings.get("YUNSHU_MLX_MAX_MB_PER_BUFFER")
    if wanted is None:
        if _MB_VAR in os.environ:
            return os.environ[_MB_VAR]
        wanted = DEFAULT_MB_CAP
    value = str(int(wanted))
    if _mb_applied and _mb_applied[0] != value:
        logger.warning(
            "%s=%s asked for by this load, but this process already runs with %s (MLX reads it once, before the first GPU op)",
            _MB_VAR,
            value,
            _mb_applied[0],
        )
        return _mb_applied[0]
    os.environ[_MB_VAR] = value
    if not _mb_applied:
        _mb_applied.append(value)
    return value


_INT8_VAR = "MLX_ENABLE_INT8_QMM"
_int8_applied: list[str] = []


def apply_int8_qmm() -> str | None:
    """Set MLX's int8 activation path for affine quantized matmul: ``YUNSHU_MLX_INT8_QMM`` on / off, else (auto) the operator's
    ``MLX_ENABLE_INT8_QMM``, else MLX's own default. One value per process (MLX reads it before the first GPU op).
    Returns the value now in force, None when MLX's default holds."""
    mode = settings.get("YUNSHU_MLX_INT8_QMM")
    if mode == "auto":
        return os.environ.get(_INT8_VAR)
    value = "1" if mode == "on" else "0"
    if _int8_applied and _int8_applied[0] != value:
        logger.warning(
            "%s=%s asked for by this load, but this process already runs with %s (MLX reads it once, before the first GPU op)",
            _INT8_VAR,
            value,
            _int8_applied[0],
        )
        return _int8_applied[0]
    os.environ[_INT8_VAR] = value
    if not _int8_applied:
        _int8_applied.append(value)
    return value


def serving_env() -> dict[str, str]:
    """The MLX switches that change numbers or batching, as a model load sets them: for a test or probe that calls MLX
    without loading an engine (``os.environ.update(serving_env())`` before the first GPU op; MLX reads each once).
    Without them such a run measures MLX's defaults, among them the int8 activation path the engine turns off."""
    env = {_MB_VAR: str(int(settings.get(f"YUNSHU_{_MB_VAR}") or DEFAULT_MB_CAP))}
    mode = settings.get("YUNSHU_MLX_INT8_QMM")
    if mode != "auto":
        env[_INT8_VAR] = "1" if mode == "on" else "0"
    return env
