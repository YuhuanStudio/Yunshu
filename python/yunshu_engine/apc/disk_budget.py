"""One disk budget per SSD-cache root.

Both SSD tiers (the APC tier and the text engine's) keep one directory per checkpoint
namespace under a root. A cap that applies per namespace lets the root grow without bound:
every older fingerprint, every other model leaves its own full-size namespace behind. This
module is the shared policy:

- **global cap**: everything under the root (all namespaces together) is bounded; over the
  cap the least recently used files go first, across namespaces;
- **stale namespaces**: a namespace not touched for ``stale_days`` days, or whose checkpoint
  no longer exists / no longer matches its recorded signature, is removed before anything
  else;
- **free-space reserve**: no write is allowed to leave the volume with less than
  ``max(reserve_pct of the volume, reserve_bytes)`` free, and the effective cap is
  ``min(configured cap, what the reserve leaves the root)``, re-evaluated as space changes;
- **write failures** (ENOSPC, EIO, ...): the write is dropped, one warning is logged, and
  spilling pauses until free space is back; the request that triggered it never sees it.

Nothing here touches what a cache file contains.
"""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import heapq
import json
import logging
import os
import re
import shutil
import stat
import threading
import time
import weakref
from collections import Counter
from collections.abc import Callable, Iterable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SUFFIX = ".safetensors"
SUFFIXES = (
    SUFFIX,
    ".yscx",
    ".apcchunk",
)  # raw checkpoint files, the zstd containers of lower storage tiers, and shared checkpoint chunks (apc_chunks)
MARKER = "namespace.json"
WRITTEN_FILE = "written.json"
WRITTEN_DAYS = 14
_TMP_DIGITS = re.compile(r"\.tmp\d+$")
ROOT_NS = "."  # files that sit directly under a bucket of the root (no model namespace)
_BUCKET = re.compile(r"^[0-9a-f]$|^hybrid_snapshots$")
# Anything a namespace directory may legitimately hold; a directory with other files is
# never removed wholesale.
_NS_EXTRA = (
    "index.db",
    "index.db-wal",
    "index.db-shm",
    "index.json",
    "span_plans.json",  # the APC manager's explicit split plans
    MARKER,
)
# names a temp file of this cache starts with: the sweep leaves anything else alone
_OWN_TMP = re.compile(
    r"^(exact_|shard_|chunk_|span_plans\.|namespace\.|index\.)|\.(safetensors|apcchunk|yscx)\."
)
GIB = 1 << 30
# A temp file younger than this may belong to a write in flight.
TMP_GRACE_S = 600.0


def disk_usage(path):  # indirection so tests can simulate a full volume
    return shutil.disk_usage(path)


def _probe(path: Path) -> Path:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def reserve_bytes(path: Path, pct: float, min_bytes: int) -> int:
    """Free space that must remain on ``path``'s volume: max(pct of the volume, min_bytes)."""
    total = disk_usage(_probe(path)).total
    return int(max(total * pct / 100.0, min_bytes))


def is_tmp(name: str) -> bool:
    # MLX's own temp names end in ".tmp<digits>" (``x.safetensors.tmp3684687641``): 24 GB of them from killed writers
    # sat in production's cache on 12-11, never swept
    return (
        name.endswith(".tmp") or ".tmp." in name or _TMP_DIGITS.search(name) is not None
    )


def cache_dirs(root: Path) -> list[Path]:
    """The folders under ``root`` this cache owns: a namespace with its marker, or a text-tier bucket. Never
    through a link, and nothing else (a model folder under the root is not ours)."""
    out: list[Path] = []
    with contextlib.suppress(OSError):
        for d in root.iterdir():
            if d.is_symlink() or not d.is_dir():
                continue
            if _BUCKET.match(d.name) or is_namespace(d):
                out.append(d)
    return out


def sweep_old_tmp(root: Path, now: float) -> int:
    """Remove the temp files killed writers left in this cache's folders (older than TMP_GRACE_S); returns the
    bytes."""
    freed = 0
    for d in cache_dirs(root):
        for parent, _dirs, files in os.walk(d, followlinks=False):
            for name in files:
                if not (is_tmp(name) and _OWN_TMP.search(name)):
                    continue
                p = Path(parent, name)
                with contextlib.suppress(OSError):
                    st = p.lstat()
                    if stat.S_ISREG(st.st_mode) and now - st.st_mtime >= TMP_GRACE_S:
                        p.unlink()
                        freed += st.st_size
    return freed


def written_by_day(root: Path) -> dict[str, int]:
    """``{iso date: bytes}`` the cache under ``root`` has written; empty when unknown."""
    try:
        raw = json.loads((root / WRITTEN_FILE).read_text())
        return {str(k): int(v) for k, v in raw.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def is_enospc(exc: BaseException) -> bool:
    import errno

    return isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT)


def sweep_tmp(directory: Path, stem: str | None = None) -> None:
    """Remove temp siblings a failed write may have left (``<stem>.*`` that are temps, or
    for the text tier ``<stem>.safetensors.*.tmp``)."""
    with contextlib.suppress(OSError):
        pattern = f"{stem}.*" if stem else "*"
        for p in directory.glob(pattern):
            if p.is_file() and is_tmp(p.name):
                p.unlink(missing_ok=True)


@dataclass
class _Entry:
    path: Path
    size: int
    mtime: float
    ns: str


@dataclass
class BudgetStatus:
    root: str
    used: int = 0
    namespaces: dict[str, int] = field(default_factory=dict)
    cap: int | None = None
    effective_cap: int | None = None
    free: int = 0
    reserve: int = 0
    paused: bool = False


def write_marker(ns_dir: Path, model_path: str | None, signature: str | None) -> None:
    """Record which checkpoint a namespace was written for, so ``gc`` can tell it is dead."""
    with contextlib.suppress(OSError):
        ns_dir.mkdir(parents=True, exist_ok=True)
        (ns_dir / MARKER).write_text(
            json.dumps({"model_path": model_path, "signature": signature})
        )


def is_namespace(ns_dir: Path) -> bool:
    """True when ``ns_dir`` is a cache namespace of ours: a real directory (not a link) holding our marker. The
    cache directory is user-chosen and may hold other things (models); only what lies in such a directory is counted,
    evicted or removed."""
    marker = ns_dir / MARKER
    try:
        if ns_dir.is_symlink() or marker.is_symlink():
            return False
        raw = json.loads(marker.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(raw, dict) and {"model_path", "signature"} <= raw.keys()


def ensure_marker(ns_dir: Path) -> None:
    """Mark a directory a store writes into as ours; an existing marker (which names the checkpoint) stays."""
    if not is_namespace(ns_dir):
        write_marker(ns_dir, None, None)


def namespace_orphaned(ns_dir: Path) -> str | None:
    """Why this namespace can no longer match a local checkpoint, or None when it can
    (or when that cannot be told: no marker, a hub id)."""
    try:
        marker = json.loads((ns_dir / MARKER).read_text())
        path = marker.get("model_path")
        sig = marker.get("signature")
    except (OSError, ValueError, AttributeError):
        return None
    if not path or not str(path).startswith(("/", "~")):
        return None
    local = Path(str(path)).expanduser()
    if not local.exists():
        return "checkpoint gone"
    if sig:
        from yunshu_engine.apc.fingerprint import checkpoint_fingerprint

        try:
            if checkpoint_fingerprint(str(path), digest_size=8) != sig:
                return "checkpoint changed"
        except Exception:
            return None
    return None


def _ns_of(root: Path, p: Path) -> str:
    try:
        parts = p.relative_to(root).parts
    except ValueError:
        return ROOT_NS
    if len(parts) < 2 or _BUCKET.match(parts[0]):
        return ROOT_NS
    return parts[0]


def namespaces(root: Path) -> list[Path]:
    """The cache namespaces directly under ``root`` (``is_namespace``)."""
    try:
        return [p for p in root.iterdir() if p.is_dir() and is_namespace(p)]
    except OSError:
        return []


def scan_root(root: Path) -> list[_Entry]:
    """Every cache file of every namespace under ``root``. Nothing else is listed, and no link is followed."""
    out: list[_Entry] = []
    for ns in namespaces(root):
        for p in (q for suffix in SUFFIXES for q in ns.rglob(f"*{suffix}")):
            try:
                if p.is_symlink() or not p.is_file() or is_tmp(p.name):
                    continue
                st = p.stat()
            except OSError:
                continue
            out.append(_Entry(p, st.st_size, st.st_mtime, ns.name))
    return out


def namespace_last_used(root: Path, ns: str, entries: list[_Entry]) -> float:
    ts = [e.mtime for e in entries if e.ns == ns]
    with contextlib.suppress(OSError):
        ts.append((root / ns).stat().st_mtime)
    return max(ts, default=0.0)


def removable_namespace(ns_dir: Path) -> bool:
    """True when the directory is a namespace of ours and holds only things a cache namespace creates."""
    if not is_namespace(ns_dir):
        return False
    try:
        for p in ns_dir.rglob("*"):
            if p.is_dir():
                continue
            if p.name.endswith(SUFFIXES) or is_tmp(p.name) or p.name in _NS_EXTRA:
                continue
            return False
    except OSError:
        return False
    return True


AUTO_CAP_SHARE = 0.25
AUTO_CAP_MAX_GIB = 64.0


def auto_cap_gb(path: Path | str) -> float:
    """Default SSD cache cap: a quarter of the volume holding ``path``, at most 64 GiB
    (a 128 GB disk: 32; 256 GB and up: 64). The free-space reserve still applies on top."""
    try:
        total = disk_usage(_probe(Path(path).expanduser())).total
    except OSError:
        return AUTO_CAP_MAX_GIB / 2
    return float(min(AUTO_CAP_MAX_GIB, AUTO_CAP_SHARE * total / GIB))


def resolve_cap_gb(configured: float | None, path: Path | str) -> float:
    """The configured cap in GiB (0 = no configured cap), or the auto cap when unset."""
    return float(configured) if configured is not None else auto_cap_gb(path)


def _weak(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` without keeping its store alive: a bound method is held by a ``WeakMethod`` (the budget is a per-root
    process singleton, so a strong reference would pin the store, its model and every cache it holds after unload).
    The returned callable gives ``None`` once the store is gone."""
    if not hasattr(fn, "__self__"):
        return fn
    ref = weakref.WeakMethod(fn)  # type: ignore[arg-type]

    def call(*args: Any) -> Any:
        method = ref()
        return None if method is None else method(*args)

    return call


class DiskBudget:
    """The budget of one cache root; shared by every store that writes under it."""

    SCAN_TTL_S = 15.0
    PRUNE_EVERY_S = 60.0

    def __init__(
        self,
        root: Path | str,
        *,
        cap_bytes: int = 0,
        reserve_pct: float = 10.0,
        reserve_min_bytes: int = 20 * GIB,
        stale_days: float = 7.0,
        recheck_s: float = 30.0,
        label: str = "SSD cache",
    ):
        self.root = Path(root).expanduser()
        self.cap_bytes = int(cap_bytes)
        self.reserve_pct = float(reserve_pct)
        self.reserve_min_bytes = int(reserve_min_bytes)
        self.stale_days = float(stale_days)
        self.recheck_s = float(recheck_s)
        self.label = label
        # lock order: yunshu_engine/apc_locks.py (budget before chunk_refs; enforce holds this while it evicts)
        self._lock = threading.RLock()
        # path -> entry, the running total and a lazy oldest-first heap, so a write or an eviction costs O(log files)
        self._entries: dict[Path, _Entry] | None = None
        self._total = 0
        self._heap: list[tuple[float, int, Path]] = []
        self._seq = 0
        self._scanned = 0.0
        self._paused_at: float | None = None
        self._warned = False
        self._last_prune = float("-inf")
        # namespace -> callable(path) that drops a file of a live store (index + unlink)
        self._owners: dict[str, Callable[[Path], bool]] = {}
        self._protected: dict[str, Callable[[], set[Path]]] = {}
        self.evictions = 0
        self.dropped_writes = 0
        # files a restore is about to read: cleanup leaves them. A leaf lock: nothing is taken under it
        self._holds: Counter[Path] = Counter()
        self._hold_lock = threading.Lock()
        # set after an eviction whose space did not show up: nothing more is evicted until free space is above it
        self._reserve_floor: int | None = None
        self._reserve_retry_at = 0.0

    # ── bookkeeping ─────────────────────────────────────────────────────
    def register_owner(
        self,
        ns: str,
        evict: Callable[[Path], bool] | None = None,
        protected: Callable[[], set[Path]] | None = None,
    ) -> None:
        with self._lock:
            if evict is not None:
                self._owners[ns] = _weak(evict)
            if protected is not None:
                self._protected[ns] = _weak(protected)

    def hold(self, paths: Iterable[Path]) -> None:
        """Keep ``paths`` (and their namespace) out of cleanup until ``unhold``."""
        with self._hold_lock:
            self._holds.update(paths)

    def unhold(self, paths: Iterable[Path]) -> None:
        with self._hold_lock:
            self._holds.subtract(paths)
            self._holds = +self._holds

    def held(self) -> set[Path]:
        with self._hold_lock:
            return set(self._holds)

    def count_written(self, size: int) -> None:
        """Add ``size`` bytes to today's total in ``<root>/written.json`` (the drive's wear, kept WRITTEN_DAYS)."""
        # a file lock: two processes (and two threads) share this total
        with (
            contextlib.suppress(OSError),
            open(self.root / f"{WRITTEN_FILE}.lock", "a") as lock,
        ):
            fcntl.flock(lock, fcntl.LOCK_EX)
            days = written_by_day(self.root)
            today = datetime.date.today().isoformat()
            days[today] = days.get(today, 0) + int(size)
            tmp = self.root / f"{WRITTEN_FILE}.tmp"
            tmp.write_text(json.dumps(dict(sorted(days.items())[-WRITTEN_DAYS:])))
            tmp.replace(self.root / WRITTEN_FILE)

    def written_today(self) -> int:
        return written_by_day(self.root).get(datetime.date.today().isoformat(), 0)

    def _install(self, entries: list[_Entry]) -> None:
        """Replace the table with ``entries`` (a full scan, or what is left after a namespace removal)."""
        self._entries = {e.path: e for e in entries}
        self._total = sum(e.size for e in self._entries.values())
        self._seq = 0
        self._heap = []
        for e in self._entries.values():
            self._seq += 1
            self._heap.append((e.mtime, self._seq, e.path))
        heapq.heapify(self._heap)

    def _ensure(self, force: bool = False) -> dict[Path, _Entry]:
        with self._lock:
            now = time.monotonic()
            if force or self._entries is None or now - self._scanned > self.SCAN_TTL_S:
                self._install(scan_root(self.root))
                self._scanned = now
            assert self._entries is not None
            return self._entries

    def _scan(self, force: bool = False) -> list[_Entry]:
        with self._lock:
            return list(self._ensure(force).values())

    def forget(self, path: Path) -> None:
        """A file a store removed by itself (a checkpoint that went with its chunk, a chunk nothing references)."""
        with self._lock:
            self._forget(path)

    def _forget(self, path: Path) -> None:
        e = self._entries.pop(path, None) if self._entries is not None else None
        if e is not None:
            self._total -= e.size

    def note_written(self, path: Path, size: int | None = None) -> None:
        with self._lock:
            self._warned = False  # a write landed: the next failure warns again
            if self._entries is None:
                return
            if size is None:
                try:
                    size = path.stat().st_size
                except OSError:
                    return
            self._forget(path)
            e = _Entry(path, int(size), time.time(), _ns_of(self.root, path))
            self._entries[path] = e
            self._total += e.size
            self._seq += 1
            heapq.heappush(self._heap, (e.mtime, self._seq, path))

    def used(self) -> int:
        with self._lock:
            self._ensure()
            return self._total

    def reserve(self) -> int:
        return reserve_bytes(self.root, self.reserve_pct, self.reserve_min_bytes)

    def free(self) -> int:
        return int(disk_usage(_probe(self.root)).free)

    def effective_cap(self, room: int = 0) -> int | None:
        """min(configured cap, what the free-space reserve leaves this root). None when
        neither bounds it (cap 0 and the volume cannot be read)."""
        limits = []
        if self.cap_bytes > 0:
            limits.append(self.cap_bytes)
        with contextlib.suppress(OSError):
            limits.append(max(0, self.used() + self.free() - self.reserve() - room))
        return min(limits) if limits else None

    # ── write admission ─────────────────────────────────────────────────
    @property
    def paused(self) -> bool:
        return self._paused_at is not None

    def allow_write(self, size: int) -> bool:
        """May a file of ``size`` bytes be written now? False while paused (until free
        space is back) or when it would eat into the reserve."""
        try:
            free, reserve = self.free(), self.reserve()
        except OSError:
            return not self.paused
        ok = free - int(size) >= reserve
        with self._lock:
            pausing = (
                self._paused_at is not None
                and time.monotonic() - self._paused_at < self.recheck_s
            )
        # a write the pause refuses anyway must not cost a file
        if not ok and not pausing and self._evict_for_reserve(int(size)):
            with contextlib.suppress(OSError):
                ok = self.free() - int(size) >= reserve
        with self._lock:
            if self._paused_at is not None:
                if ok and time.monotonic() - self._paused_at >= self.recheck_s:
                    self._paused_at = None
                    logger.info("%s: space recovered, spilling resumed", self.label)
                else:
                    ok = False
            if not ok:
                self.dropped_writes += 1
                if not self._warned and self._paused_at is None:
                    self._warned = True
                    logger.warning(
                        "%s: write skipped, %.1f GiB free would fall under the %.1f GiB "
                        "reserve; checkpoints are not spilled until space is back",
                        self.label,
                        free / GIB,
                        reserve / GIB,
                    )
        return ok

    def _evict_for_reserve(self, size: int) -> bool:
        """The volume is under the free-space reserve: ``enforce`` shrinks the cache's own files to what the reserve leaves
        (R2-MEMORY M11), and makes room for the ``size`` bytes being written only when they can fit at all (a write that
        cannot fit must not cost the files it cannot use the space of). Deleted space may not show up (APFS snapshots),
        and every next write would delete more: when less than half of it appeared, nothing more is evicted until free
        space is above what it was plus half of the deleted bytes, however long that takes. True when anything was freed."""
        try:
            used, free = self.used(), self.free()
            if used <= 0:
                return False
            with self._lock:
                if time.monotonic() < self._reserve_retry_at:
                    return False
                floor = self._reserve_floor
                if floor is not None:
                    if free <= floor:
                        return False
                    self._reserve_floor = None
                room = size if used + free - self.reserve() >= size else 0
                freed = self.enforce(keep=set(self._protected), room=room)
                if freed <= 0:
                    self._reserve_retry_at = time.monotonic() + self.recheck_s
                    return False
                if self.free() - free < freed // 2:
                    self._reserve_floor = free + freed // 2
            return True
        except Exception:
            logger.warning("%s: budget enforcement failed", self.label, exc_info=True)
            return False

    def record_failure(self, exc: BaseException) -> None:
        """A write failed: pause spilling (one warning, no traceback)."""
        with self._lock:
            self.dropped_writes += 1
            self._paused_at = time.monotonic()
            if not self._warned:
                self._warned = True
                logger.warning(
                    "%s: write failed (%s); dropped, spilling paused until space is back",
                    self.label,
                    exc,
                )

    # ── eviction ────────────────────────────────────────────────────────
    def _drop(self, e: _Entry) -> bool:
        owner = self._owners.get(e.ns)
        try:
            dropped = owner(e.path) if owner is not None else None
            if owner is not None and dropped is not None:
                if not dropped:
                    return False
            # no live store owns the namespace (never registered, or the store was unloaded): remove the file
            else:
                e.path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("%s: cannot remove %s (%s)", self.label, e.path.name, exc)
            return False
        self.evictions += 1
        return True

    def prune_stale(
        self, *, now: float | None = None, keep: AbstractSet[str] = frozenset()
    ):
        """Remove namespaces unused for ``stale_days`` or orphaned; returns
        ``[(namespace, reason, bytes)]``."""
        now = time.time() if now is None else now
        removed = []
        with self._lock:
            entries = self._scan(force=True)
            names = {e.ns for e in entries}
            with contextlib.suppress(OSError):
                names.update(
                    p.name
                    for p in self.root.iterdir()
                    if p.is_dir() and not _BUCKET.match(p.name)
                )
            in_use = {_ns_of(self.root, p) for p in self.held()}
            for ns in sorted(names - {ROOT_NS} - set(keep) - in_use):
                d = self.root / ns
                reason = namespace_orphaned(d)
                if reason is None and self.stale_days > 0:
                    last = namespace_last_used(self.root, ns, entries)
                    if now - last >= self.stale_days * 86400:
                        reason = f"unused {self.stale_days:g}+ days"
                if reason is None or not d.is_dir() or not removable_namespace(d):
                    continue
                size = sum(e.size for e in entries if e.ns == ns)
                shutil.rmtree(d, ignore_errors=True)
                removed.append((ns, reason, size))
                self.evictions += sum(1 for e in entries if e.ns == ns)
            self._prune_window_dirs(keep)
            # after the removals: deleting a file touches its directory, which would restart the stale clock
            swept = sweep_old_tmp(self.root, now)
            if swept:
                logger.info(
                    "%s: removed %.1f GiB of unfinished temp files",
                    self.label,
                    swept / GIB,
                )
            if removed:
                gone = {r[0] for r in removed}
                self._install([e for e in entries if e.ns not in gone])
                logger.info(
                    "%s: removed %d stale namespace(s), %.1f GiB",
                    self.label,
                    len(removed),
                    sum(r[2] for r in removed) / GIB,
                )
        return removed

    def _prune_window_dirs(self, keep: AbstractSet[str]) -> None:
        """The drafter windows live beside the root (``<root>.dflash-window/<namespace>``), outside this budget:
        a window directory whose namespace is gone would stay for ever."""
        windows = self.root.with_name(self.root.name + ".dflash-window")
        with contextlib.suppress(OSError):
            for d in windows.iterdir():
                if d.name in keep or not d.is_dir() or (self.root / d.name).exists():
                    continue
                if all(
                    p.is_file() and (p.name.endswith(".npy") or is_tmp(p.name))
                    for p in d.iterdir()
                ):
                    shutil.rmtree(d, ignore_errors=True)

    def enforce(
        self,
        *,
        keep: AbstractSet[str] = frozenset(),
        protect: AbstractSet[Path] = frozenset(),
        room: int = 0,
    ):
        """Stale namespaces first, then least recently used files across all namespaces
        until the root is within its effective cap, with ``room`` bytes
        left above the reserve for a file about to be written. Returns bytes freed."""
        with self._lock:
            before = self.used()
            if time.monotonic() - self._last_prune >= self.PRUNE_EVERY_S:
                self._last_prune = time.monotonic()
                self.prune_stale(keep=keep)
            cap = self.effective_cap(room)
            if cap is None:
                return before - self.used()
            self._ensure()
            if self._total > cap:
                busy = set(protect) | self.held()
                for fn in self._protected.values():
                    with contextlib.suppress(Exception):
                        busy |= fn() or set()
                kept: list[tuple[float, int, Path]] = []
                while self._total > cap and self._heap:
                    item = heapq.heappop(self._heap)
                    e = (
                        self._entries.get(item[2])
                        if self._entries is not None
                        else None
                    )
                    if e is None or e.mtime != item[0]:
                        continue  # superseded or already gone: a stale heap item
                    with contextlib.suppress(OSError):
                        touched = e.path.stat().st_mtime
                        if touched > e.mtime:  # used since it was listed
                            e.mtime = touched
                            self._seq += 1
                            heapq.heappush(self._heap, (touched, self._seq, e.path))
                            continue
                    if e.path in busy:
                        kept.append(item)
                        continue
                    if self._drop(e):
                        self._forget(e.path)
                    else:
                        kept.append(item)
                for item in kept:
                    heapq.heappush(self._heap, item)
            return before - self._total

    def status(self) -> BudgetStatus:
        entries = self._scan(force=True)
        ns: dict[str, int] = {}
        for e in entries:
            ns[e.ns] = ns.get(e.ns, 0) + e.size
        try:
            free, reserve = self.free(), self.reserve()
        except OSError:
            free = reserve = 0
        return BudgetStatus(
            root=str(self.root),
            used=sum(ns.values()),
            namespaces=ns,
            cap=self.cap_bytes or None,
            effective_cap=self.effective_cap(),
            free=free,
            reserve=reserve,
            paused=self.paused,
        )


_REGISTRY: dict[str, DiskBudget] = {}
_REG_LOCK = threading.Lock()


def budget_for(root: Path | str, *, cap_bytes: int, label: str) -> DiskBudget:
    """The shared budget of ``root`` (one per root per process), configured from settings."""
    from yunshu_engine import settings

    key = str(Path(root).expanduser().resolve())
    with _REG_LOCK:
        b = _REGISTRY.get(key)
        if b is None:
            b = DiskBudget(
                root,
                cap_bytes=cap_bytes,
                reserve_pct=float(settings.get("YUNSHU_CACHE_RESERVE_PCT")),
                reserve_min_bytes=int(
                    float(settings.get("YUNSHU_CACHE_RESERVE_GB")) * GIB
                ),
                stale_days=float(settings.get("YUNSHU_CACHE_STALE_DAYS")),
                label=label,
            )
            _REGISTRY[key] = b
        else:
            b.cap_bytes = int(cap_bytes)
        return b
