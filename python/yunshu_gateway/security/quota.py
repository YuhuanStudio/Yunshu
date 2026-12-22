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
import logging
import os
import threading
import time
from collections.abc import Callable, Collection
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from yunshu_gateway.stores._jsonstore import atomic_write_json

from .principal import QuotaExceededError

logger = logging.getLogger(__name__)

BUCKET_S = 300
N_BUCKETS = 288  # 24 h
FLUSH_S = 30.0
# how long the clock has to stay behind the recorded usage before that usage is moved: a clock turned back and
# forth again must not take the window with it
_BEHIND_CONFIRM_S = 300.0
# days newer than this stay in keys-usage.json; older ones are appended to keys-usage-days.jsonl once
HOT_DAYS = 2


def _day(t: float) -> str:
    return datetime.fromtimestamp(t, tz=UTC).strftime("%Y-%m-%d")


class _State:
    """Mutable counters of one key (guarded by the ledger lock)."""

    __slots__ = (
        "behind_since",
        "buckets",
        "days",
        "inflight",
        "last_used",
        "newest",
        "req_sum",
        "reserved",
        "tok_sum",
    )

    def __init__(self) -> None:
        self.buckets: list[list[int]] = []  # [bucket_idx, requests, tokens], ascending
        self.newest = 0  # the highest bucket index held
        self.behind_since: float | None = None  # monotonic: the clock is behind that
        self.req_sum = 0
        self.tok_sum = 0
        # tokens held by running requests (their max_tokens) until they settle
        self.reserved = 0
        self.inflight = 0
        self.last_used: float | None = None
        self.days: dict[str, dict[str, int]] = {}

    def prune(self, now_idx: int) -> None:
        if self.newest <= now_idx + 1:
            self.behind_since = None
        elif self.behind_since is None:
            self.behind_since = time.monotonic()
        elif time.monotonic() - self.behind_since >= _BEHIND_CONFIRM_S:
            self._clock_was_ahead(now_idx)
            self.behind_since = None
        cutoff = now_idx - N_BUCKETS + 1
        while self.buckets and self.buckets[0][0] < cutoff:
            _, r, t = self.buckets.pop(0)
            self.req_sum -= r
            self.tok_sum -= t

    def _clock_was_ahead(self, now_idx: int) -> None:
        """Buckets from the future would never leave the window, and would hold everything behind them in it:
        count what they hold as used now."""
        requests = tokens = 0
        past = []
        for b in sorted(self.buckets):
            if b[0] > now_idx:
                requests, tokens = requests + b[1], tokens + b[2]
            else:
                past.append(b)
        if past and past[-1][0] == now_idx:
            past[-1] = [now_idx, past[-1][1] + requests, past[-1][2] + tokens]
        else:
            past.append([now_idx, requests, tokens])
        self.buckets, self.newest = past, now_idx

    def bucket(self, now_idx: int) -> list[int]:
        self.newest = max(self.newest, now_idx)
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
        self._write_failing = False
        # usage writes run off the event loop: one at a time, in snapshot order
        self._write_lock = threading.Lock()
        self.archive_path = usage_path.with_name("keys-usage-days.jsonl")
        self._flush_thread: threading.Timer | None = None
        self._writing = False
        self._archive_cache: (
            tuple[tuple[int, int, int, int], dict[tuple[str, str], dict[str, int]]]
            | None
        ) = None
        # archive lines carry the id of the move that wrote them; only moves up to this id are committed by the main file
        self._committed_move = 0
        self._load()
        self._drop_uncommitted()

    def _load(self) -> None:
        try:
            data = json.loads(self.usage_path.read_text())
            state, committed = self._parse(data)
        except FileNotFoundError:
            self._commit_every_archived_move()
            return
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            self._set_aside(exc)
            return
        self._state, self._committed_move = state, committed

    @staticmethod
    def _parse(data: Any) -> tuple[dict[str, _State], int]:
        state: dict[str, _State] = {}
        for kid, d in (data.get("keys") or {}).items():
            st = state.setdefault(kid, _State())
            st.last_used = d.get("last_used")
            st.days = {
                k: {m: int(v) for m, v in row.items()}
                for k, row in (d.get("days") or {}).items()
            }
            st.buckets = [list(map(int, b)) for b in d.get("buckets") or []]
            st.req_sum = sum(b[1] for b in st.buckets)
            st.tok_sum = sum(b[2] for b in st.buckets)
            st.newest = max((b[0] for b in st.buckets), default=0)
            st.prune(int(time.time() // BUCKET_S))
        return state, int(data.get("last_move_id") or 0)

    def _set_aside(self, exc: Exception) -> None:
        """The usage file is damaged: keep a copy, start the counters from zero, keep the archived history."""
        aside = self.usage_path.with_name(
            f"{self.usage_path.name}.unreadable-{int(time.time())}"
        )
        with contextlib.suppress(OSError):
            os.link(self.usage_path, aside)
        logger.error(
            "API key usage file %s cannot be read (%s): the quota window starts again from zero; "
            "a copy is kept at %s.",
            self.usage_path,
            exc,
            aside,
        )
        self._commit_every_archived_move()

    def _commit_every_archived_move(self) -> None:
        """Without the main file nothing says which moves were committed: keep the whole history."""
        with contextlib.suppress(OSError):
            for ln in self.archive_path.read_text(encoding="ascii").splitlines():
                with contextlib.suppress(ValueError, TypeError, AttributeError):
                    move = int(json.loads(ln).get("move") or 0)
                    self._committed_move = max(self._committed_move, move)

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
                    "last_move_id": self._committed_move,
                    "keys": {
                        kid: {
                            "last_used": st.last_used,
                            # copies: serialised outside the lock while counting goes on
                            "days": {d: dict(row) for d, row in st.days.items()},
                            "buckets": [list(b) for b in st.buckets],
                        }
                        for kid, st in self._state.items()
                        if kid in live
                    },
                }
                self._dirty = False
                self._last_flush = time.monotonic()
            move = 0
            if old:
                move = self._committed_move + 1
                try:
                    with self.archive_path.open("a", encoding="ascii") as f:
                        for kid, day, row in old:
                            f.write(
                                json.dumps(
                                    {"key": kid, "day": day, "move": move, **row}
                                )
                                + "\n"
                            )
                    payload["last_move_id"] = move
                except (
                    OSError
                ):  # keep them in the main file until the archive is writable
                    move = 0
                    self._restore(old, payload)
                    self._drop_uncommitted()  # a partial append is void
            try:
                self._write(self.usage_path, payload)
            except OSError as exc:
                # the move is not committed: its archive lines are void and the days stay live
                if move:
                    self._restore(old, payload)
                    self._drop_uncommitted()
                with self._lock:
                    self._dirty = True  # still to be written
                if not self._write_failing:
                    self._write_failing = True
                    logger.warning(
                        "cannot save API key usage to %s (%s); it is kept in memory and retried",
                        self.usage_path,
                        exc,
                    )
                return
            self._write_failing = False
            self._committed_move = cast(int, payload["last_move_id"])

    def _restore(self, old: list, payload: dict) -> None:
        with self._lock:
            for kid, day, row in old:
                st = self._state.get(kid)
                if st is not None:
                    cur = st.days.setdefault(day, {})
                    if cur is not row:
                        for m, v in row.items():
                            cur[m] = cur.get(m, 0) + v
                    payload["keys"][kid]["days"][day] = dict(cur)

    def _drop_uncommitted(self) -> None:
        """Remove archive lines of a move the main file never committed (a crash between the append and the main write)."""
        try:
            lines = self.archive_path.read_text(encoding="ascii").splitlines()
        except OSError:
            return
        keep = []
        for ln in lines:
            try:
                if int(json.loads(ln).get("move") or 0) > self._committed_move:
                    continue
            except (ValueError, TypeError, AttributeError):
                pass
            keep.append(ln)
        if len(keep) != len(lines):
            with contextlib.suppress(OSError):
                tmp = self.archive_path.with_name(self.archive_path.name + ".tmp")
                tmp.write_text("".join(ln + "\n" for ln in keep), encoding="ascii")
                os.replace(tmp, self.archive_path)

    def _archived(self) -> dict[tuple[str, str], dict[str, int]]:
        """The archived days; a day archived twice (a late increment re-created it) adds up. The parse is cached by the file's
        (mtime_ns, size, inode); callers must not mutate the result."""
        try:
            stt = self.archive_path.stat()
            sig = (stt.st_mtime_ns, stt.st_size, stt.st_ino, self._committed_move)
        except OSError:
            self._archive_cache = None
            return {}
        if self._archive_cache is not None and self._archive_cache[0] == sig:
            return self._archive_cache[1]
        out: dict[tuple[str, str], dict[str, int]] = {}
        try:
            lines = self.archive_path.read_text(encoding="ascii").splitlines()
        except OSError:
            return out
        for ln in lines:
            with contextlib.suppress(ValueError, TypeError, KeyError):
                d = json.loads(ln)
                if int(d.get("move") or 0) > self._committed_move:
                    continue  # an uncommitted move: its days are still in the main file
                row = {
                    m: int(v) for m, v in d.items() if m not in ("key", "day", "move")
                }
                cur = out.setdefault((d["key"], d["day"]), {})
                for m, v in row.items():
                    cur[m] = cur.get(m, 0) + v
        self._archive_cache = (sig, out)
        return out

    def _write(self, path: Path, payload: dict) -> None:
        atomic_write_json(path, payload, private=True, ensure_ascii=True, indent=1)

    def _maybe_flush(self) -> None:
        """Called on the event loop: the write runs on a background thread, ``FLUSH_S`` after the last one. A timer
        rather than the next request, so the last usage before an idle spell is saved too."""
        if not self._dirty:
            return
        with self._lock:
            delay = max(0.0, FLUSH_S - (time.monotonic() - self._last_flush))
            if self._flush_thread is not None:
                if self._writing or delay > 0:
                    return  # it will be written by the thread already there
                self._flush_thread.cancel()  # due now: do not wait for the timer
            timer = threading.Timer(delay, self._flush_due)
            timer.name = "api-key-usage-flush"
            timer.daemon = True
            self._flush_thread = timer
            timer.start()

    def _flush_due(self) -> None:
        with self._lock:
            self._writing = True
        try:
            self.flush()
        finally:
            with self._lock:
                self._writing = False
                if self._flush_thread is threading.current_thread():
                    self._flush_thread = None
            self._maybe_flush()  # counted during the write, or the write failed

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
            if tpd and st.tok_sum + st.reserved >= tpd:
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

    def check_tokens(self, key_id: str, quotas: dict, now: float) -> None:
        """Raise ``QuotaExceededError`` when the key's daily tokens are spent; nothing is counted or held."""
        tpd = quotas.get("tokens_per_day")
        if not tpd:
            return
        idx = int(now // BUCKET_S)
        with self._lock:
            st = self._state.setdefault(key_id, _State())
            st.prune(idx)
            if st.tok_sum + st.reserved >= tpd:
                raise QuotaExceededError(
                    "tokens_per_day",
                    f"Daily token quota exceeded for this API key (limit {tpd}).",
                    self._retry(st, idx, now, 2),
                )

    def reserve(self, key_id: str, quotas: dict, tokens: int, now: float) -> int:
        """Hold up to ``tokens`` (a request's max_tokens) against ``tokens_per_day`` until ``unreserve``: concurrent
        requests and one long max_tokens can no longer overshoot the limit. The hold is cut to the room left; a key
        with no room raises ``QuotaExceededError``. Returns what was held (0 when the key has no token quota)."""
        tpd = quotas.get("tokens_per_day")
        if not tpd or tokens <= 0:
            return 0
        idx = int(now // BUCKET_S)
        with self._lock:
            st = self._state.setdefault(key_id, _State())
            st.prune(idx)
            room = tpd - st.tok_sum - st.reserved
            if room <= 0:
                raise QuotaExceededError(
                    "tokens_per_day",
                    f"Daily token quota exceeded for this API key (limit {tpd}).",
                    self._retry(st, idx, now, 2),
                )
            held: int = min(tokens, room)
            st.reserved += held
            return held

    def unreserve(self, key_id: str | None, tokens: int) -> None:
        if not key_id or tokens <= 0:
            return
        with self._lock:
            st = self._state.get(key_id)
            if st is not None:
                st.reserved = max(0, st.reserved - tokens)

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
        # a flush is not between "left the state" and "in the archive"
        with self._write_lock:
            by_key: dict[str, dict[str, dict[str, int]]] = {}
            # parsed outside the accounting lock
            for (k, day), row in self._archived().items():
                by_key.setdefault(k, {})[day] = row
            with self._lock:
                live = {
                    kid: {day: dict(d) for day, d in st.days.items()}
                    for kid, st in self._state.items()
                    if kid in names and not (key_id and kid != key_id)
                }
        for kid, days in live.items():
            merged = {day: dict(d) for day, d in by_key.get(kid, {}).items()}
            for day, d in days.items():
                cur = merged.setdefault(day, {})
                for m, v in d.items():
                    cur[m] = cur.get(m, 0) + v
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
