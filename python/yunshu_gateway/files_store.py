"""Local file store behind the Files and Batch APIs, plus file-reference helpers.

Layout under the store root (default ``~/.yunshu/files``)::

    blobs/<id>          raw bytes
    meta/<id>.json      metadata (one JSON object per file)
    batches/<id>.json   batch record; ``<id>.in.jsonl`` normalized input,
                        ``<id>.out.jsonl`` / ``<id>.err.jsonl`` partial outputs

Ownership: a file records the actor that uploaded it (``owner``; the static token and
auth-disabled mode are the actor ``owner``, a managed key is ``key:<id>``). A key with only the
infer scope sees its own files; the static token, auth-disabled mode and admin-scope keys see
all; files without an owner (stored before this field existed) stay open. A file the caller
may not see reads as not found.
Ids are validated against a strict pattern before they ever touch a path, so
traversal is impossible. All writes are atomic (temp file + ``os.replace``).
"""

from __future__ import annotations

import builtins
import contextlib
import contextvars
import json
import mimetypes
import os
import re
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from yunshu_engine import settings

from .ownership import may_access, valid_handle
from .stores._jsonstore import StoreError, atomic_write, cut_torn_line

_ID_RE = re.compile(r"^(file|batch|msgbatch)[_-][0-9a-f]{24}$")
_lock = threading.RLock()


# (actor, admin) of the request resolving file references; None = no per-caller check
ACCESS: contextvars.ContextVar[tuple[str, bool] | None] = contextvars.ContextVar(
    "yunshu_file_access", default=None
)


@contextlib.contextmanager
def file_access(actor: str, admin: bool):
    """Within the block, ``resolve_file_refs`` / ``resolve_file_block`` only see files the
    caller owns (or all, for an admin)."""
    token = ACCESS.set((actor, admin))
    try:
        yield
    finally:
        ACCESS.reset(token)


class FileStoreError(StoreError):
    """Store-level error carrying an HTTP status."""


class StoreFullError(FileStoreError):
    """The disk under the store has no room above the cache free-space reserve: 507, never a 500."""

    reason = "disk free-space reserve"

    def __init__(self, needed_bytes: int):
        self.needed_bytes = int(needed_bytes)
        super().__init__(
            507,
            "The disk this store lives on would fall below its free-space reserve "
            f"(YUNSHU_CACHE_RESERVE_PCT / YUNSHU_CACHE_RESERVE_GB): {self.needed_bytes / (1 << 20):.0f} MiB "
            "more free space is needed",
            "insufficient_storage",
        )


class FileNotFound(FileStoreError):  # noqa: N818
    def __init__(self, file_id: str):
        super().__init__(404, f"No such file: '{file_id}'", "file_not_found")


class FileTooLarge(FileStoreError):  # noqa: N818
    def __init__(self, limit: int):
        super().__init__(413, f"File exceeds the {limit} byte limit", "file_too_large")


def new_id(prefix: str = "file") -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


def valid_id(value: str) -> bool:
    return valid_handle(_ID_RE, value)


def normalize_id(value: str) -> str:
    """Accept the OpenAI-style ``file-...`` spelling for our ``file_...`` ids."""
    if isinstance(value, str) and value.startswith("file-"):
        return "file_" + value[5:]
    return value


def guess_mime(
    filename: str | None = None, data: bytes | None = None, declared: str | None = None
) -> str:
    """Best-effort content type: declared (if specific) > magic bytes > name."""
    if declared and declared not in ("application/octet-stream", "binary/octet-stream"):
        return declared.split(";")[0].strip()
    if data:
        head = data[:16]
        if head.startswith(b"%PDF"):
            return "application/pdf"
        if head.startswith(b"\x89PNG"):
            return "image/png"
        if head.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if head.startswith((b"GIF87a", b"GIF89a")):
            return "image/gif"
        if head[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return "image/webp"
    if filename:
        guessed, _ = mimetypes.guess_type(filename)
        if guessed:
            return guessed
        if filename.lower().endswith((".jsonl", ".ndjson")):
            return "application/x-jsonl"
    return "application/octet-stream"


# Files younger than this are never garbage-collected: a put() writes the blob and then
# its metadata, so a fresh blob without metadata may simply be in flight.
GC_GRACE_SECONDS = 600
# a record this fresh is not cached: a same-size rewrite inside the timestamp granularity would be missed
_RACY_NS = 2_000_000_000


class FileStore:
    def _reserve_shortfall(self, incoming: int) -> int:
        """Bytes of free space missing for writing ``incoming`` bytes without leaving the volume under the cache
        free-space reserve (the same policy the prefix cache's SSD tier keeps); 0 when there is room. An infer key
        could otherwise fill the disk with uploads."""
        import shutil

        from yunshu_engine import settings
        from yunshu_engine.apc.disk_budget import GIB, reserve_bytes

        reserve = reserve_bytes(
            self.root,
            float(settings.get("YUNSHU_CACHE_RESERVE_PCT")),
            int(float(settings.get("YUNSHU_CACHE_RESERVE_GB")) * GIB),
        )
        try:
            probe = self.root
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            free = shutil.disk_usage(probe).free
        except OSError:
            return 0
        return max(0, reserve - (free - incoming))

    def _below_reserve(self, incoming: int) -> bool:
        return self._reserve_shortfall(incoming) > 0

    def __init__(self, root: Path, max_bytes: int, ttl_days: float | None = None):
        self.root = Path(root)
        self.max_bytes = int(max_bytes)
        self.ttl_days = ttl_days
        self.max_total_bytes = 0  # 0 = unlimited
        self._total: int | None = (
            None  # blob bytes, walked once and then moved by put / delete / gc
        )
        self._json_cache: dict[
            Path, tuple[tuple[int, int, int, int], dict]
        ] = {}  # parsed records by (mtime_ns, size, inode, ctime_ns)
        for sub in ("blobs", "meta", "batches"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            self.gc()

    # -- housekeeping --------------------------------------------------------
    def total_bytes(self) -> int:
        if self._total is None:
            total = 0
            for p in (self.root / "blobs").iterdir():
                with contextlib.suppress(OSError):
                    total += p.stat().st_size
            self._total = total
        return self._total

    def held_bytes(self) -> int:
        """Bytes held by uploads and batch files, counting hard links only once."""
        total = self.total_bytes()
        seen = set()
        for p in (self.root / "batches").glob("*.jsonl"):
            try:
                st = p.stat()
                key = (st.st_dev, st.st_ino)
                if key in seen:
                    continue
                seen.add(key)
                rec = self.load_batch(p.name.split(".")[0])
                fid = (
                    rec.get("input_file_id")
                    if rec and p.name.endswith(".in.jsonl")
                    else None
                )
                if (
                    fid
                    and self._blob(fid).exists()
                    and self._blob(fid).stat().st_ino == st.st_ino
                ):
                    continue
                total += st.st_size
            except OSError:
                continue
        return total

    def _blob_gone(self, fid: str) -> None:
        """Unlink a blob and take its size off the running total."""
        try:
            size = self._blob(fid).stat().st_size
        except OSError:
            return
        self._blob(fid).unlink(missing_ok=True)
        if self._total is not None:
            self._total = max(0, self._total - size)

    def _record(self, p: Path) -> dict | None:
        """A JSON record, parsed again only when the file changed."""
        try:
            st = p.stat()
        except OSError:
            self._json_cache.pop(p, None)
            return None
        sig = (st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns)
        hit = self._json_cache.get(p)
        if hit is not None and hit[0] == sig:
            return dict(hit[1])
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(rec, dict):
            return None
        # a file written within the timestamp granularity may be rewritten unseen
        if time.time_ns() - st.st_mtime_ns > _RACY_NS:
            self._json_cache[p] = (sig, rec)
        else:
            self._json_cache.pop(p, None)
        return dict(rec)

    def _records(self, d: Path, pattern: str) -> list[dict]:
        out, seen = [], set()
        for p in d.glob(pattern):
            seen.add(p)
            if (rec := self._record(p)) is not None:
                out.append(rec)
        for gone in [k for k in self._json_cache if k.parent == d and k not in seen]:
            del self._json_cache[gone]
        return out

    def gc(self) -> int:
        """Remove crash leftovers and expired files; returns how many entries went.

        Stale ``.tmp`` files, blobs without metadata, metadata without a blob (all older
        than the grace period, so an in-flight put is untouched) and expired files.
        """
        removed = 0
        now = time.time()
        old = now - GC_GRACE_SECONDS
        blobs, metas = self.root / "blobs", self.root / "meta"

        def stale(p: Path) -> bool:
            try:
                stat = p.stat()
                # a batch input is a hard link and keeps the upload's age: its ctime says when the link was made
                linked = p.name.endswith(".in.jsonl")
                born = max(stat.st_mtime, stat.st_ctime) if linked else stat.st_mtime
                return born < old
            except OSError:
                return False

        with _lock:
            for d in (blobs, metas):
                for p in d.glob(".*.tmp"):
                    if stale(p):
                        p.unlink(missing_ok=True)
                        removed += 1
            for p in list(blobs.glob("file_*")):
                if not self._meta(p.name).exists() and stale(p):
                    p.unlink(missing_ok=True)
                    removed += 1
            for p in list(metas.glob("file_*.json")):
                try:
                    meta = json.loads(p.read_text())
                except (OSError, ValueError):
                    meta = None
                fid = p.name.removesuffix(".json")
                expired = bool(
                    meta and meta.get("expires_at") and meta["expires_at"] <= now
                )
                if (
                    expired
                    or meta is None
                    or (not self._blob(fid).exists() and stale(p))
                ):
                    if meta is None and not stale(p):
                        continue
                    self._blob(fid).unlink(missing_ok=True)
                    p.unlink(missing_ok=True)
                    removed += 1
            if removed:
                self._total = None  # recomputed by the next quota check
            for p in list((self.root / "batches").glob("*.in.jsonl")):
                record = p.with_name(p.name.removesuffix(".in.jsonl") + ".json")
                if not record.exists() and stale(p):  # stopped between the two writes
                    p.unlink(missing_ok=True)
                    removed += 1
            removed += self._expire_batches(now)
        return removed

    def _expire_batches(self, now: float) -> int:
        """Ended batches go after the files' own lifetime (``ttl_days``; kept when unset)."""
        if not self.ttl_days:
            return 0
        removed = 0
        for p in list((self.root / "batches").glob("*.json")):
            try:
                rec = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            ended = max(
                (
                    rec.get(k) or 0
                    for k in ("completed_at", "cancelled_at", "expired_at", "failed_at")
                ),
                default=0,
            )
            if rec.get("status") in ("completed", "cancelled", "expired", "failed"):
                if ended and ended + self.ttl_days * 86400 <= now:
                    self.delete_batch(rec["id"])
                    removed += 1
        return removed

    # -- paths -------------------------------------------------------------
    def _check(self, file_id: str) -> str:
        file_id = normalize_id(file_id)
        if not valid_id(file_id):
            raise FileNotFound(str(file_id)[:80])
        return file_id

    def _blob(self, fid: str) -> Path:
        return self.root / "blobs" / fid

    def _meta(self, fid: str) -> Path:
        return self.root / "meta" / f"{fid}.json"

    # -- files -------------------------------------------------------------
    def put(
        self,
        data: bytes,
        filename: str,
        purpose: str = "user_data",
        mime_type: str | None = None,
        expires_after: int | None = None,
        downloadable: bool = False,
        owner: str = "",
    ) -> dict[str, Any]:
        if len(data) > self.max_bytes:
            raise FileTooLarge(self.max_bytes)
        now = int(time.time())
        expires_at = None
        if expires_after is not None:
            expires_at = now + int(expires_after)
        elif self.ttl_days:
            expires_at = now + int(self.ttl_days * 86400)
        fid = new_id("file")
        meta = {
            "id": fid,
            "filename": os.path.basename(filename or "") or "file",
            "purpose": purpose,
            "bytes": len(data),
            "mime_type": guess_mime(filename, data, mime_type),
            "created_at": now,
            "expires_at": expires_at,
            "downloadable": bool(downloadable),
        }
        if owner:
            meta["owner"] = owner
        with _lock:
            if self.max_total_bytes:
                if self.held_bytes() + len(data) > self.max_total_bytes:
                    self.gc()  # reap expired files before refusing
                if self.held_bytes() + len(data) > self.max_total_bytes:
                    raise FileStoreError(
                        413,
                        f"File store is full (limit {self.max_total_bytes} bytes)",
                        "storage_quota_exceeded",
                    )
            if self._below_reserve(len(data)):
                self.gc()  # reap expired files before refusing
                if self._below_reserve(len(data)):
                    raise StoreFullError(max(1, self._reserve_shortfall(len(data))))
            atomic_write(self._blob(fid), data)
            if self._total is not None:
                self._total += len(data)
            try:
                atomic_write(self._meta(fid), json.dumps(meta).encode())
            except BaseException:
                self._blob_gone(fid)
                raise
        return meta

    def get_meta_for(self, file_id: str, actor: str, admin: bool) -> dict[str, Any]:
        """``get_meta`` for a caller: a file it may not see reads as not found."""
        meta = self.get_meta(file_id)
        if not may_access(meta.get("owner"), actor, admin):
            raise FileNotFound(file_id)
        return meta

    def get_meta(self, file_id: str) -> dict[str, Any]:
        fid = self._check(file_id)
        try:
            meta: dict[str, Any] = json.loads(self._meta(fid).read_text())
        except (FileNotFoundError, ValueError):
            raise FileNotFound(file_id) from None
        if meta.get("expires_at") and meta["expires_at"] <= time.time():
            self.delete(fid)
            raise FileNotFound(file_id)
        return meta

    def read(self, file_id: str) -> bytes:
        meta = self.get_meta(file_id)
        try:
            return self._blob(meta["id"]).read_bytes()
        except FileNotFoundError:
            raise FileNotFound(file_id) from None

    def blob_path(self, file_id: str) -> Path:
        return self._blob(self.get_meta(file_id)["id"])

    def delete(self, file_id: str) -> None:
        fid = self._check(file_id)
        with _lock:
            m = self._meta(fid)
            if not m.exists():
                raise FileNotFound(file_id)
            self._blob_gone(fid)
            m.unlink(missing_ok=True)

    def list(self, purpose: str | None = None) -> list[dict[str, Any]]:
        """All live files, newest first (ties broken by id for stable paging)."""
        out = []
        for meta in self._records(self.root / "meta", "file_*.json"):
            if meta.get("expires_at") and meta["expires_at"] <= time.time():
                with contextlib.suppress(FileStoreError):
                    self.delete(meta["id"])
                continue
            if purpose and meta.get("purpose") != purpose:
                continue
            out.append(meta)
        out.sort(key=lambda m: (m["created_at"], m["id"]), reverse=True)
        return out

    # -- batch state -------------------------------------------------------
    def _bpath(self, bid: str, suffix: str = ".json") -> Path:
        if not valid_id(bid):
            raise FileNotFound(str(bid)[:80])
        return self.root / "batches" / f"{bid}{suffix}"

    def save_batch(self, rec: dict[str, Any]) -> None:
        with _lock:
            atomic_write(self._bpath(rec["id"]), json.dumps(rec).encode())

    def load_batch(self, bid: str) -> dict[str, Any] | None:
        try:
            return cast(dict[str, Any], json.loads(self._bpath(bid).read_text()))
        except (FileNotFoundError, ValueError):
            return None

    def update_batch(self, bid: str, **fields: Any) -> dict[str, Any] | None:
        """Read-modify-write under the lock so concurrent cancels are not lost."""
        with _lock:
            rec = self.load_batch(bid)
            if rec is None:
                return None
            rec.update(fields)
            self.save_batch(rec)
            return rec

    def change_batch(
        self, bid: str, change: Callable[[dict[str, Any]], dict[str, Any] | None]
    ) -> tuple[dict[str, Any] | None, bool]:
        """Decide and write under the lock, from the record as it is now (finalizing runs in a
        thread): ``change(rec)`` returns the fields to set, or None to leave it. (record, written)."""
        with _lock:
            rec = self.load_batch(bid)
            fields = None if rec is None else change(rec)
            if rec is None or fields is None:
                return rec, False
            rec.update(fields)
            self.save_batch(rec)
            return rec, True

    def list_batches(self, api: str) -> builtins.list[dict[str, Any]]:
        out = []
        for rec in self._records(self.root / "batches", "*.json"):
            if rec.get("api") == api:
                out.append(rec)
        out.sort(key=lambda r: (r["created_at"], r["id"]), reverse=True)
        return out

    def delete_batch(self, bid: str) -> None:
        for suffix in (".json", ".in.jsonl", ".out.jsonl", ".err.jsonl"):
            self._bpath(bid, suffix).unlink(missing_ok=True)

    def write_batch_input(self, bid: str, data: bytes) -> None:
        """A new batch's request file, under the same limits as an uploaded file."""
        with _lock:
            if (
                self.max_total_bytes
                and self.held_bytes() + len(data) > self.max_total_bytes
            ):
                self.gc()
                if self.held_bytes() + len(data) > self.max_total_bytes:
                    raise FileStoreError(
                        413,
                        f"File store is full (limit {self.max_total_bytes} bytes)",
                        "storage_quota_exceeded",
                    )
            if self._below_reserve(len(data)):
                self.gc()
                if self._below_reserve(len(data)):
                    raise StoreFullError(max(1, self._reserve_shortfall(len(data))))
            atomic_write(self.batch_file(bid, "in"), data)

    def batch_file(self, bid: str, kind: str) -> Path:
        """kind: in | out | err."""
        return self._bpath(bid, f".{kind}.jsonl")

    def append_line(self, bid: str, kind: str, line: dict[str, Any]) -> None:
        path = self.batch_file(bid, kind)
        with _lock:
            cut_torn_line(path)
            with open(path, "ab") as fh:
                fh.write(json.dumps(line, separators=(",", ":")).encode() + b"\n")
                fh.flush()
                os.fsync(fh.fileno())

    def read_lines(self, bid: str, kind: str) -> builtins.list[dict[str, Any]]:
        p = self.batch_file(bid, kind)
        if not p.exists():
            return []
        out = []
        for raw in p.read_bytes().split(b"\n"):
            if raw.strip():
                try:
                    out.append(json.loads(raw))
                except ValueError:
                    continue  # torn last line after a crash
        return out


_store: FileStore | None = None


def get_store() -> FileStore:
    """Process-wide store; rebuilt when the configured directory changes."""
    global _store
    root = settings.get("YUNSHU_FILES_DIR") or str(Path.home() / ".yunshu" / "files")
    root = str(Path(str(root)).expanduser())
    with _lock:
        if _store is None or str(_store.root) != root:
            _store = FileStore(
                Path(root),
                int(settings.get("YUNSHU_FILES_MAX_BYTES")),
                settings.get("YUNSHU_FILES_TTL_DAYS"),
            )
            _store.max_total_bytes = int(settings.get("YUNSHU_FILES_MAX_TOTAL_BYTES"))
        else:
            _store.max_bytes = int(settings.get("YUNSHU_FILES_MAX_BYTES"))
            _store.ttl_days = settings.get("YUNSHU_FILES_TTL_DAYS")
            _store.max_total_bytes = int(settings.get("YUNSHU_FILES_MAX_TOTAL_BYTES"))
        return _store


def reset_store() -> None:
    global _store
    _store = None
