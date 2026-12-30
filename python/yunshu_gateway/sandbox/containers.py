"""Per-container workspaces with idle expiry and a total-size cap.

A container is a directory ``<root>/<id>/`` (``work/``, ``home/``, ``tmp/``, ``out/``) that the sandbox
may write; its bookkeeping lives outside it in ``<root>/.meta/<id>.json`` so sandboxed code cannot
extend its own lifetime. Ids are validated before they touch a path.
"""

from __future__ import annotations

import builtins
import contextlib
import json
import os
import re
import secrets
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from yunshu_engine import settings
from yunshu_gateway.ownership import valid_handle

from .supervisor import dir_bytes

# "container_" ids belong to the Anthropic API, "cntr_" ids to OpenAI's /v1/containers; both name one
# directory kind, so a container made through either API can be used through the other.
_ID = re.compile(r"^(container|cntr)_[0-9a-f]{24}$")
PREFIXES = ("container", "cntr")
MEMORY_LIMITS = {"1g": 1024, "4g": 4096, "16g": 16384, "64g": 65536}
SUBDIRS = ("work", "home", "tmp", "out")
MAX_TOTAL_BYTES = 2 * 1024**3
MAX_CONTAINER_BYTES = (
    1024**3
)  # one container's files; enforced while code runs, not only at gc


class ContainerError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code  # "not_found" | "expired" | "invalid"
        self.message = message


@dataclass(frozen=True)
class Container:
    id: str
    path: Path
    created_at: float
    last_active: float
    expires_at: float
    name: str | None = None
    ttl_s: float = 0.0  # this container's idle lifetime
    # OpenAI memory_limit label: a ceiling under the server's setting
    memory_limit: str | None = None
    # None: the server's allowlist; (): no network
    network_allow: tuple[str, ...] | None = None
    # paths (relative to work/) put there through an API
    user_files: tuple[str, ...] = ()
    owner: str = ""  # the API key / actor that created it ("" = unowned)

    @property
    def work(self) -> Path:
        return self.path / "work"

    @property
    def home(self) -> Path:
        return self.path / "home"

    @property
    def tmp(self) -> Path:
        return self.path / "tmp"

    @property
    def out(self) -> Path:
        return self.path / "out"


def valid_id(value: str) -> bool:
    return valid_handle(_ID, value)


_dir_size = dir_bytes
RESCAN_S = 30.0  # a running process writes behind the file APIs: one background walk per this many seconds


class ContainerManager:
    def __init__(
        self,
        root: Path,
        ttl_s: float,
        max_total_bytes: int = MAX_TOTAL_BYTES,
        clock=time.time,
    ):
        self.root = root
        self.ttl_s = ttl_s
        self.max_total_bytes = max_total_bytes
        self.clock = clock
        self._lock = threading.RLock()
        # bytes per container: moved by the sandbox's own file APIs (note_delta), corrected by a bounded-rate
        # background walk and by a fresh walk before any quota decision that would delete
        self._sizes: dict[str, int] = {}
        self._last_rescan = time.monotonic()
        self._rescanning = False
        self.rescan_s = RESCAN_S
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with contextlib.suppress(OSError):
            os.chmod(self.root, 0o700)
        (self.root / ".meta").mkdir(exist_ok=True, mode=0o700)

    # ── bookkeeping ──────────────────────────────────────────────────────────
    def _meta(self, cid: str) -> Path:
        return self.root / ".meta" / f"{cid}.json"

    def _write_meta(self, cid: str, created: float, last: float, **extra) -> None:
        old = self._read_meta(cid) if extra.pop("keep", True) else {}
        data = {**old, **extra, "created_at": created, "last_active": last}
        tmp = self._meta(cid).with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self._meta(cid))

    def _read_meta(self, cid: str) -> dict:
        try:
            m = json.loads(self._meta(cid).read_text())
        except (OSError, ValueError):
            return {}
        return m if isinstance(m, dict) else {}

    def _load(self, cid: str) -> Container:
        try:
            m = json.loads(self._meta(cid).read_text())
        except (OSError, ValueError):
            raise ContainerError(
                "not_found", f"Container '{cid}' was not found."
            ) from None
        if not isinstance(m, dict):
            raise ContainerError("not_found", f"Container '{cid}' was not found.")
        last = float(m.get("last_active", 0))
        # the server's setting is a ceiling: lowering YUNSHU_CODE_EXECUTION_TTL_MIN shortens every
        # container, raising it never lengthens one that asked for less
        asked = float(m.get("ttl_s") or 0)
        ttl = min(asked, self.ttl_s) if asked else self.ttl_s
        net = m.get("network_allow")
        return Container(
            cid,
            self.root / cid,
            float(m.get("created_at", last)),
            last,
            last + ttl,
            name=m.get("name"),
            ttl_s=ttl,
            memory_limit=m.get("memory_limit"),
            network_allow=tuple(net) if isinstance(net, list) else None,
            user_files=tuple(m.get("user_files") or ()),
            owner=str(m.get("owner") or ""),
        )

    # ── lifecycle ────────────────────────────────────────────────────────────
    def create(
        self,
        *,
        prefix: str = "container",
        name: str | None = None,
        ttl_s: float | None = None,
        memory_limit: str | None = None,
        network_allow: list[str] | None = None,
        owner: str = "",
    ) -> Container:
        if prefix not in PREFIXES:
            raise ContainerError("invalid", f"unknown container id prefix '{prefix}'")
        with self._lock:
            self.gc()
            cid = prefix + "_" + secrets.token_hex(12)
            base = self.root / cid
            base.mkdir(mode=0o700)
            for s in SUBDIRS:
                (base / s).mkdir(mode=0o700)
            now = self.clock()
            extra: dict = {}
            if name is not None:
                extra["name"] = name
            if ttl_s is not None:
                extra["ttl_s"] = float(ttl_s)
            if memory_limit is not None:
                extra["memory_limit"] = memory_limit
            if network_allow is not None:
                extra["network_allow"] = list(network_allow)
            if owner:
                extra["owner"] = owner
            self._write_meta(cid, now, now, keep=False, **extra)
            self._sizes[cid] = 0
            return self._load(cid)

    def list(self, prefix: str | None = None) -> list[Container]:
        """Live containers, oldest first (expired ones are removed on the way)."""
        with self._lock:
            self.gc()
            out = []
            for d in self.root.iterdir():
                if d.name.startswith(".") or not valid_id(d.name):
                    continue
                if prefix and not d.name.startswith(prefix + "_"):
                    continue
                with contextlib.suppress(ContainerError):
                    out.append(self._load(d.name))
            return sorted(out, key=lambda c: (c.created_at, c.id))

    def add_user_file(self, cid: str, rel: str) -> None:
        with self._lock:
            c = self._load(cid)
            if rel not in c.user_files:
                self._write_meta(
                    cid,
                    c.created_at,
                    c.last_active,
                    user_files=[*c.user_files, rel],
                )

    def drop_user_file(self, cid: str, rel: str) -> None:
        with self._lock:
            c = self._load(cid)
            if rel in c.user_files:
                self._write_meta(
                    cid,
                    c.created_at,
                    c.last_active,
                    user_files=[f for f in c.user_files if f != rel],
                )

    def get(self, cid: str, *, touch: bool = True) -> Container:
        if not valid_id(cid):
            raise ContainerError("invalid", f"'{cid}' is not a container id.")
        with self._lock:
            c = self._load(cid)
            if c.expires_at <= self.clock() or not c.path.is_dir():
                self.delete(cid)
                raise ContainerError(
                    "expired",
                    f"Container '{cid}' has expired; send the request without the container parameter.",
                )
            if touch:
                self._write_meta(cid, c.created_at, self.clock())
                c = self._load(cid)
            return c

    def delete(self, cid: str) -> None:
        if not valid_id(cid):
            return
        with self._lock:
            for hook in list(_delete_hooks):
                with contextlib.suppress(Exception):
                    hook(cid)
            shutil.rmtree(self.root / cid, ignore_errors=True)
            self._sizes.pop(cid, None)
            with contextlib.suppress(OSError):
                self._meta(cid).unlink()

    def note_delta(self, cid: str, delta: int) -> None:
        """A file API changed this container's files by ``delta`` bytes."""
        with self._lock:
            if cid in self._sizes:
                self._sizes[cid] = max(0, self._sizes[cid] + delta)

    def _size(self, cid: str) -> int:
        if (
            cid not in self._sizes
        ):  # first sight (a container from before this process started)
            self._sizes[cid] = _dir_size(self.root / cid)
        return self._sizes[cid]

    def rescan(self, names: builtins.list[str] | None = None) -> None:
        """Walk the containers' trees (all live ones by default) and replace the counters."""
        if names is None:
            names = [
                d.name
                for d in self.root.iterdir()
                if not d.name.startswith(".") and valid_id(d.name)
            ]
        sizes = {n: _dir_size(self.root / n) for n in names}
        with self._lock:
            for n, v in sizes.items():
                if (self.root / n).is_dir():
                    self._sizes[n] = v
            self._last_rescan = time.monotonic()

    def _rescan_later(self, names: builtins.list[str]) -> None:
        """At most one background walk at a time, at most one per ``rescan_s``."""
        if self._rescanning or time.monotonic() - self._last_rescan < self.rescan_s:
            return
        self._rescanning = True

        def run() -> None:
            try:
                self.rescan(names)
            finally:
                self._rescanning = False

        threading.Thread(target=run, name="container-rescan", daemon=True).start()

    def busy(self, cid: str) -> bool:
        """True when a command is running in the container, or one of its cells waits for the
        client's tool results.

        Background GC leaves such a container alone: it would remove the directory the sandbox
        process is writing into, and drop the lock that serialises runs in it. An explicit delete
        still removes it. A check that raises counts as busy — the safe answer is to leave it."""
        for check in list(_busy_checks):
            try:
                if check(cid):
                    return True
            except Exception:
                return True
        return False

    def gc(self) -> int:
        """Delete expired containers, orphans, then the oldest until the cap holds. Returns count.

        A container with a command running in it is never one of the ones deleted here."""
        removed = 0
        with self._lock:
            now = self.clock()
            live: list[tuple[float, str]] = []
            for d in self.root.iterdir():
                if d.name.startswith(".") or not valid_id(d.name):
                    continue
                try:
                    c = self._load(d.name)
                except ContainerError:
                    self.delete(d.name)  # no bookkeeping: left over from a crash
                    removed += 1
                    continue
                if c.expires_at <= now and not self.busy(d.name):
                    self.delete(d.name)
                    removed += 1
                else:
                    live.append((c.last_active, d.name))
            for m in (self.root / ".meta").glob("container_*.json"):
                if not (self.root / m.stem).is_dir():
                    with contextlib.suppress(OSError):
                        m.unlink()
            names = [n for _, n in live]
            for stale in [n for n in self._sizes if n not in set(names)]:
                del self._sizes[stale]
            total = sum(self._size(n) for n in names)
            if total > self.max_total_bytes:
                self.rescan(
                    names
                )  # the cached counters may be behind a running process
                total = sum(self._sizes[n] for n in names)
            else:
                self._rescan_later(names)
            sizes = {n: self._sizes[n] for n in names}
            for _last, name in sorted(live):
                if total <= self.max_total_bytes:
                    break
                if self.busy(name):
                    continue
                self.delete(name)
                total -= sizes[name]
                removed += 1
        return removed

    def usage_bytes(self, cid: str) -> int:
        return _dir_size(self.root / cid)


_delete_hooks: list = []  # called with the id before a container's files are removed
_busy_checks: list = []  # called with the id; True = a command is running in that container


def on_delete(hook) -> None:
    if hook not in _delete_hooks:
        _delete_hooks.append(hook)


def on_busy(check) -> None:
    if check not in _busy_checks:
        _busy_checks.append(check)


_mgr: ContainerManager | None = None
_mgr_lock = threading.Lock()


def get_manager() -> ContainerManager:
    """Process-wide manager; rebuilt when the configured root or TTL changes."""
    global _mgr
    root = Path(str(settings.get("YUNSHU_CODE_EXECUTION_ROOT"))).expanduser()
    ttl = float(settings.get("YUNSHU_CODE_EXECUTION_TTL_MIN")) * 60.0
    with _mgr_lock:
        if _mgr is None or _mgr.root != root:
            _mgr = ContainerManager(root, ttl)
        else:
            _mgr.ttl_s = ttl
        return _mgr


def reset_manager() -> None:
    global _mgr
    _mgr = None


def note_delta(container_path, delta: int) -> None:
    """Tell the process-wide manager that files under ``container_path`` changed by ``delta`` bytes."""
    m = _mgr
    if m is not None and delta:
        p = Path(container_path)
        if p.parent == m.root or p.parent.resolve() == m.root.resolve():
            m.note_delta(p.name, delta)
