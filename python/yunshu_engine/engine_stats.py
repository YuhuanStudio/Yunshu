"""Engine stats and cache snapshots (APC, memory admission, busy accounting, kv-cache stats).

Moved verbatim from engine.py (ARCH s12, no behaviour change). Engine inherits StatsMixin.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, cast

logger = logging.getLogger("yunshu_engine.engine")


class StatsMixin:
    # Provided by Engine and the other mixins (declared for the type checker only; no attribute is created here).
    _apc_backend: Any
    _apc_refusal: Any
    _batch_runner: Any
    _has_vision: bool
    _is_vlm: bool
    _model_path: str
    _num_requests_processed: int
    _total_reasoning_tokens: int
    _running: bool
    _start_time: float
    _text_prompt_cache: Any

    if TYPE_CHECKING:

        @property
        def is_loaded(self) -> bool: ...

    # ── Stats ──

    def apc_snapshot(self) -> dict | None:
        """Prefix-cache (APC) occupancy and counters; None when the cache is off."""
        apc = self._apc_backend
        if apc is None:
            return None
        try:
            return cast(
                "dict | None",
                apc.snapshot() if hasattr(apc, "snapshot") else apc.stats_snapshot(),
            )
        except Exception:
            logger.debug("APC snapshot unavailable", exc_info=True)
            return None

    def apc_overview(self, max_entries: int = 200) -> dict | None:
        """Tiers, lookup counters and capped entry metadata (cache browser); None if APC is off."""
        apc = self._apc_backend
        fn = getattr(apc, "cache_overview", None)
        return fn(max_entries) if callable(fn) else None

    def apc_clear(self, tier: str) -> dict | None:
        """Drop one APC tier (``ram`` / ``warm`` / ``ssd``); None when the cache is off."""
        apc = self._apc_backend
        fn = getattr(apc, "clear_tier", None)
        if tier == "ram" and callable(fn):
            runner = self._batch_runner
            release = getattr(runner, "release_held_decode", None)
            if callable(release):
                # a finished reply's cache still held for its follow-up would be stored after the clear
                release()
        return fn(tier) if callable(fn) else None

    def apc_release_idle(self) -> dict | None:
        """Give the prefix cache's idle checkpoints back (a Metal live-buffer refusal); None when off.

        Runs on the MLX thread like every other cache call. The buffers a finished reply is still held
        for go back first: they are idle too, and they would be stored again after the release."""
        apc = self._apc_backend
        fn = getattr(apc, "release_idle_checkpoints", None)
        if not callable(fn):
            return None
        runner = self._batch_runner
        release = getattr(runner, "release_held_decode", None)
        if callable(release):
            release()
        gave: dict | None = fn()
        return gave

    def memory_admission_snapshot(self) -> dict | None:
        """Memory-admission counters and live headroom (None when the gate is off)."""
        runner = self._batch_runner
        gate = getattr(runner, "memory_gate", None)
        if runner is None or gate is None:
            return None
        snap: dict = gate.snapshot()
        snap["held_now"] = runner.memory_held()
        return snap

    def live_kv_bytes(self) -> tuple[int, int] | None:
        """``(held, idle)`` bytes of the live KV and state of the rows in flight (the memory ledger's ``live_kv``); None
        before a model is loaded or when the read raced a step."""
        fn = getattr(self._batch_runner, "live_kv_bytes", None)
        return fn() if callable(fn) else None

    def busy_snapshot(self) -> dict | None:
        """GPU-busy accounting of the batch runner (None before a model is loaded)."""
        runner = self._batch_runner
        return runner.busy_snapshot() if runner is not None else None

    def get_kv_cache_stats(self) -> dict:
        """Same shape as the text engine's, so /debug/kv-cache and /metrics cover both."""
        snap = self.apc_snapshot()
        if snap is None:
            return {"prefix_cache": {"enabled": False}}
        return {
            "apc": snap,
            "prefix_cache": {
                "enabled": True,
                "entries": snap.get("entries", 0),
                "hits": snap.get("lookups_hit", 0),
                "misses": snap.get("lookups_miss", 0),
            },
        }

    def get_stats(self) -> dict:
        uptime = time.monotonic() - self._start_time if self._start_time else 0.0
        stats = {
            "model": self._model_path,
            "loaded": self.is_loaded,
            "running": self._running,
            "has_vision": self._has_vision,
            "is_vlm": self._is_vlm,
            "num_requests_processed": self._num_requests_processed,
            "reasoning_tokens": self._total_reasoning_tokens,
            "uptime_seconds": uptime,
            "text_prompt_cache": self._text_prompt_cache.stats,
        }
        runner = self._batch_runner
        counts = getattr(runner, "phase_counts", None)
        if callable(counts):
            try:
                c = counts()
                # /debug/requests and the console's debug view read these two names.
                stats["active"] = c["prefill"] + c["decode"]
                stats["waiting"] = c["queued"]
                stats["phases"] = c
            except Exception:
                logger.debug("phase counts unavailable", exc_info=True)
        from . import fallbacks

        layer_blocks = getattr(runner, "layer_blocks", None)
        if layer_blocks:
            # per plan kind: block / served / native (reason) and the layer count
            stats["layer_blocks"] = layer_blocks
        # silent-fallback rule: counted, next to the logged first one
        stats["fallbacks"] = fallbacks.counts()
        snap = self.apc_snapshot()
        if snap is not None:
            stats["apc"] = snap
        elif getattr(self, "_apc_refusal", None):
            stats["apc_refusal"] = self._apc_refusal
        arenas = getattr(self, "_estream_arenas", None)
        if arenas:
            from . import expert_stream

            stats["expert_streaming"] = expert_stream.stats(arenas)
        return stats
