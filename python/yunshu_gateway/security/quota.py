"""Per-key usage counters and quota windows.

288 five-minute buckets with running sums keep memory bounded and a check O(1) amortised. ``keys-usage.json`` holds the
counters (per-day usage, the rolling window, ``last_used``); it is flushed at most every ``FLUSH_S`` seconds and at
exit, on a background thread so the event loop never waits for the disk. The ledger knows keys only by id and the
quotas it is handed: the key file belongs to ``key_store``.

A finished day (older than ``HOT_DAYS``) never changes again: it moves out of ``keys-usage.json`` into the append-only
``keys-usage-days.jsonl`` next to it, so a flush rewrites a file whose size does not grow with the years of history;
``usage`` merges the two.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from collections.abc import Callable, Collection
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from yunshu_gateway.stores._jsonstore import atomic_write_json

from .principal import QuotaExceededError

BUCKET_S = 300
N_BUCKETS = 288  # 24 h
FLUSH_S = 30.0
HOT_DAYS = 2  # days newer than this stay in keys-usage.json; older ones are appended to keys-usage-days.jsonl once


def _day(t: float) -> str:
    return datetime.fromtimestamp(t, tz=UTC).strftime("%Y-%m-%d")


class _State:
    """Mutable counters of one key (guarded by the ledger lock)."""

    __slots__ = ("buckets", "days", "inflight", "last_used", "req_sum", "tok_sum")

    def __init__(self) -> None:
        self.buckets: list[list[int]] = []  # [bucket_idx, requests, tokens], ascending
        self.req_sum = 0
        self.tok_sum = 0
        self.inflight = 0
        self.last_used: float | None = None
        self.days: dict[str, dict[str, int]] = {}

    def prune(self, now_idx: int) -> None:
        cutoff = now_idx - N_BUCKETS + 1
        while self.buckets and self.buckets[0][0] < cutoff:
            _, r, t = self.buckets.pop(0)
            self.req_sum -= r
            self.tok_sum -= t

    def bucket(self, now_idx: int) -> list[int]:
        if self.buckets and self.buckets[-1][0] == now_idx:
            return self.buckets[-1]
        b = [now_idx, 0, 0]
        self.buckets.append(b)
        return b


class QuotaLedger:
    def __init__(
        self, usage_path: Path, live_ids: Callable[[], Collection[str]]
    ) -> None:
        self.usage_path = usage_path
        self._live_ids = (
            live_ids  # the keys that still exist: usage of a deleted key is not written
        )
        self._lock = threading.Lock()
        self._state: dict[str, _State] = {}
        self._dirty = False
        self._last_flush = time.monotonic()
        # usage writes run off the event loop: one at a time, in snapshot order
        self._write_lock = threading.Lock()
        self.archive_path = usage_path.with_name("keys-usage-days.jsonl")
        self._flush_thread: threading.Thread | None = None
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.usage_path.read_text())
        except (OSError, ValueError):
            return
        for kid, d in (data.get("keys") or {}).items():
            st = self._state.setdefault(kid, _State())
            st.last_used = d.get("last_used")
            st.days = {
                k: {m: int(v) for m, v in row.items()}
                for k, row in (d.get("days") or {}).items()
            }
            st.buckets = [list(map(int, b)) for b in d.get("buckets") or []]
            st.req_sum = sum(b[1] for b in st.buckets)
            st.tok_sum = sum(b[2] for b in st.buckets)
            st.prune(int(time.time() // BUCKET_S))

    def ensure(self, key_ids: Collection[str]) -> None:
        with self._lock:
            for kid in key_ids:
                self._state.setdefault(kid, _State())

    def forget(self, key_id: str) -> None:
        with self._lock:
            self._state.pop(key_id, None)
            self._dirty = True

    def flush(self, force: bool = False) -> None:
        with (
            self._write_lock
        ):  # snapshot and write in one order, so an older one never wins
            with self._lock:
                if not (self._dirty or force):
                    return
                live = self._live_ids()
                cutoff = _day(time.time() - HOT_DAYS * 86400)
                old = [
                    (kid, day, st.days.pop(day))
                    for kid, st in self._state.items()
                    if kid in live
                    for day in [d for d in st.days if d < cutoff]
                ]
                payload = {
                    "version": 1,
                    "keys": {
                        kid: {
                            "last_used": st.last_used,
                            "days": st.days,
                            "buckets": st.buckets,
                        }
                        for kid, st in self._state.items()
                        if kid in live
                    },
                }
                self._dirty = False
                self._last_flush = time.monotonic()
            if old:
                try:
                    with self.archive_path.open("a", encoding="ascii") as f:
                        for kid, day, row in old:
                            f.write(json.dumps({"key": kid, "day": day, **row}) + "\n")
                except (
                    OSError
                ):  # keep them in the main file until the archive is writable
                    with self._lock:
                        for kid, day, row in old:
                            st = self._state.get(kid)
                            if st is not None:
                                st.days.setdefault(day, row)
                                payload["keys"][kid]["days"][day] = row
            with contextlib.suppress(OSError):
                self._write(self.usage_path, payload)

    def _archived(self) -> dict[tuple[str, str], dict[str, int]]:
        out: dict[tuple[str, str], dict[str, int]] = {}
        try:
            lines = self.archive_path.read_text(encoding="ascii").splitlines()
        except OSError:
            return out
        for ln in lines:
            with contextlib.suppress(ValueError, TypeError, KeyError):
                d = json.loads(ln)
                row = {m: int(v) for m, v in d.items() if m not in ("key", "day")}
                out[(d["key"], d["day"])] = row
        return out

    def _write(self, path: Path, payload: dict) -> None:
        atomic_write_json(path, payload, private=True, ensure_ascii=True, indent=1)

    def _maybe_flush(self) -> None:
        """Called on the event loop: the due write runs on a background thread."""
        if not self._dirty or time.monotonic() - self._last_flush < FLUSH_S:
            return
        with self._lock:
            if self._flush_thread is not None and self._flush_thread.is_alive():
                return
            self._flush_thread = threading.Thread(
                target=self.flush, name="api-key-usage-flush", daemon=True
            )
            self._flush_thread.start()

    def admit(self, key_id: str, quotas: dict, now: float) -> None:
        """Count a request against the key's quotas; raise ``QuotaExceededError`` (nothing counted).
        On success the key's concurrency slot is held until ``release``."""
        idx = int(now // BUCKET_S)
        with self._lock:
            st = self._state.setdefault(key_id, _State())
            st.prune(idx)
            mc = quotas.get("max_concurrent")
            if mc and st.inflight >= mc:
                raise QuotaExceededError(
                    "max_concurrent",
                    f"Too many concurrent requests for this API key (limit {mc}).",
                    1,
                )
            rpd = quotas.get("requests_per_day")
            if rpd and st.req_sum >= rpd:
                raise QuotaExceededError(
                    "requests_per_day",
                    f"Daily request quota exceeded for this API key (limit {rpd}).",
                    self._retry(st, idx, now, 1),
                )
            tpd = quotas.get("tokens_per_day")
            if tpd and st.tok_sum >= tpd:
                raise QuotaExceededError(
                    "tokens_per_day",
                    f"Daily token quota exceeded for this API key (limit {tpd}).",
                    self._retry(st, idx, now, 2),
                )
            st.bucket(idx)[1] += 1
            st.req_sum += 1
            st.inflight += 1
            st.last_used = now
            day = st.days.setdefault(_day(now), {})
            day["requests"] = day.get("requests", 0) + 1
            self._dirty = True
        self._maybe_flush()

    @staticmethod
    def _retry(st: _State, idx: int, now: float, col: int) -> int:
        """Seconds until the oldest bucket holding the counted resource leaves the window."""
        for b in st.buckets:
            if b[col]:
                return int((b[0] + N_BUCKETS) * BUCKET_S - now) + 1
        return 1

    def release(self, key_id: str | None) -> None:
        if not key_id:
            return
        with self._lock:
            st = self._state.get(key_id)
            if st is not None and st.inflight > 0:
                st.inflight -= 1

    def account(
        self,
        key_id: str | None,
        prompt: int = 0,
        completion: int = 0,
        cached: int = 0,
        error: bool = False,
        now: float | None = None,
    ) -> None:
        """Add a finished request's tokens (called once, from ``x_yunshu.record_done``) or an error."""
        if not key_id:
            return
        now = time.time() if now is None else now
        idx = int(now // BUCKET_S)
        with self._lock:
            st = self._state.get(key_id)
            if st is None:
                return
            day = st.days.setdefault(_day(now), {})
            if error:
                day["errors"] = day.get("errors", 0) + 1
            else:
                day["prompt_tokens"] = day.get("prompt_tokens", 0) + prompt
                day["completion_tokens"] = day.get("completion_tokens", 0) + completion
                day["cached_tokens"] = day.get("cached_tokens", 0) + cached
                n = prompt + completion
                st.prune(idx)
                st.bucket(idx)[2] += n
                st.tok_sum += n
            self._dirty = True
        self._maybe_flush()

    def window(self, key_id: str, now: float) -> dict[str, Any]:
        """The key's rolling window: ``last_used`` and the requests / tokens / in-flight counted now."""
        with self._lock:
            st = self._state.get(key_id)
            if st is not None:
                st.prune(int(now // BUCKET_S))
            return {
                "last_used": st.last_used if st else None,
                "window": {
                    "requests": st.req_sum if st else 0,
                    "tokens": st.tok_sum if st else 0,
                    "inflight": st.inflight if st else 0,
                },
            }

    def usage(
        self,
        names: dict[str, str],
        key_id: str | None = None,
        since: str | None = None,
    ) -> list[dict[str, Any]]:
        """Per-day rows ``{key, name, day, requests, prompt_tokens, completion_tokens, cached_tokens, errors}``;
        ``names`` maps the existing key ids to their display names."""
        rows: list[dict[str, Any]] = []
        with (
            self._write_lock,
            self._lock,
        ):  # a flush is not between "left the state" and "in the archive"
            by_key: dict[str, dict[str, dict[str, int]]] = {}
            for (k, day), row in self._archived().items():
                by_key.setdefault(k, {})[day] = row
            for kid, st in self._state.items():
                if kid not in names or (key_id and kid != key_id):
                    continue
                merged = by_key.get(kid, {}) | st.days
                for day, d in sorted(merged.items()):
                    if since and day < since:
                        continue
                    rows.append(
                        {
                            "key": kid,
                            "name": names[kid],
                            "day": day,
                            "requests": d.get("requests", 0),
                            "prompt_tokens": d.get("prompt_tokens", 0),
                            "completion_tokens": d.get("completion_tokens", 0),
                            "cached_tokens": d.get("cached_tokens", 0),
                            "errors": d.get("errors", 0),
                        }
                    )
        return rows
