"""Command-buffer commit cap for prompt-span evals.

``arch/qwen4/hooks.before_load`` raises ``MLX_MAX_MB_PER_BUFFER`` so a decode step needs no commit per expert bank.
MLX main (0.32.5+) reads that value on every commit decision and holds a command buffer's temporaries until it
completes, so a 48-layer Flash-Next prompt span built under the raised cap peaked 20-25 GiB above the 0.32.4 build
(measured: admission workspace 25.3 GB vs 1.8 GB at the stock 50 MB cap; bits unchanged). A prompt span runs under the
stock cap instead; decode keeps the raised one. A no-op on an MLX without ``mx.config`` (it read the cap once at load)."""

from __future__ import annotations

import contextlib

import mlx.core as mx

STOCK_MB_PER_BUFFER = 50


def span_commit_cap() -> contextlib.AbstractContextManager[object]:
    cfg = getattr(mx, "config", None)
    if cfg is None or not hasattr(cfg, "scoped_update"):
        return contextlib.nullcontext()
    return cfg.scoped_update(MLX_MAX_MB_PER_BUFFER=STOCK_MB_PER_BUFFER)
