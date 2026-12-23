"""Keeping the Qwen4 checkpoint's native MTP head apart from the target weights at load."""

from __future__ import annotations

from typing import Any

from yunshu_engine.mtp_checkpoint import MTP_TENSOR_PREFIXES

# ── Qwen4 checkpoint split ─────────────────────────────────────────────────


def sanitize_qwen4_checkpoint(
    model: Any, weights: dict, *, prepare: Any = None
) -> tuple[dict, dict]:
    """Keep the native head separate while upstream sanitizes target weights.

    The target has no MTP parameters: retaining them in its parameter tree
    would defeat strict loading. Return them to the caller for the independently
    loaded drafter instead of letting qwen4_exp.sanitize discard them.
    """
    prefixes = MTP_TENSOR_PREFIXES
    head = {}
    target = {}
    for key, value in weights.items():
        prefix = next((p for p in prefixes if key.startswith(p)), None)
        if prefix is None:
            target[key] = value
        else:
            name = key[len(prefix) :]
            if name in head:
                raise ValueError(f"Duplicate Qwen4 MTP tensor: {name}")
            head[name] = value
    return (prepare or model.sanitize)(target), head
