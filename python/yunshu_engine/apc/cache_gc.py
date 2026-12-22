"""Offline integrity check and garbage collection for the KV / APC SSD caches.

Both SSD tiers (the APC tier ``<dir>/<namespace>/{shard,exact}_<hex>.safetensors`` and the
text engine's ``<dir>/<bucket>/<hex>.safetensors``) already drop what they cannot read when
a server starts. What they do not do: notice a file cut short after a crash (the header
parses, the payload is missing), delete entries written by an older cache format, or collect
temp files from writes that never finished, so those pile up outside the size cap. This
module finds them, and enforces the cap on what remains.

Only files it can positively identify as cache files are ever removed; any other file in the
directory is left alone. :func:`scan` is a dry run unless ``apply=True``.
"""

from __future__ import annotations

import json
import os
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

SUFFIX = ".safetensors"
# The text tier's on-disk format marker (written by the removed ssd_kv_cache module, read by its files).
READABLE_TEXT_VERSIONS = frozenset({"1"})
MAX_HEADER = 100 * 1024 * 1024
# A temp file younger than this may belong to a write in flight.
TMP_GRACE_S = 600.0

_APC_NAME = re.compile(r"^(shard|exact)_[0-9a-f]{32}$")
_HEX = re.compile(r"^[0-9a-f]+$")


@dataclass
class Finding:
    path: str
    reason: str  # tmp-orphan | truncated | corrupt | old-format | over-cap | stale-namespace | dead-namespace
    bytes: int


@dataclass
class Report:
    root: str
    files: int = 0  # cache files seen (valid or not)
    bytes: int = 0  # bytes of valid cache files before the cap
    unrecognized: int = 0  # *.safetensors this module does not own: never touched
    findings: list[Finding] = field(default_factory=list)
    applied: bool = False
    freed: int = 0
    kept_bytes: int = 0
    cap_bytes: int | None = None
    namespaces: dict[str, int] = field(default_factory=dict)  # bytes per namespace
    stale_namespaces: list[str] = field(default_factory=list)

    def by_reason(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for f in self.findings:
            out[f.reason] = out.get(f.reason, 0) + 1
        return out


def check_file(path: Path) -> tuple[str | None, dict]:
    """``(problem, metadata)`` for one safetensors file; problem is None when it is intact.

    Intact means: a header that parses, and a file length equal to header + the end of the
    last tensor (so a file cut short, or with trailing garbage, is reported).
    """
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                return "truncated", {}
            (hlen,) = struct.unpack("<Q", raw)
            if hlen <= 0 or hlen > MAX_HEADER:
                return "corrupt", {}
            if 8 + hlen > size:
                return "truncated", {}
            header = json.loads(f.read(hlen))
    except (OSError, ValueError, struct.error):
        return "corrupt", {}
    if not isinstance(header, dict):
        return "corrupt", {}
    meta = header.get("__metadata__") or {}
    end = 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        try:
            end = max(end, int(info["data_offsets"][1]))
        except (KeyError, TypeError, ValueError, IndexError):
            return "corrupt", {}
    expected = 8 + hlen + end
    if size < expected:
        return "truncated", meta
    if size > expected:
        return "corrupt", meta
    return None, meta


def _ours(root: Path, p: Path) -> bool:
    """``p`` lies in a namespace of ours, or in a one-letter bucket of the removed text tier (only its own file
    names are acted on there). Anything else under the cache directory belongs to someone else: never touched."""
    from yunshu_engine.apc import disk_budget

    parts = p.relative_to(root).parts
    if len(parts) < 2:
        return False
    top = root / parts[0]
    if top.is_symlink():
        return False
    if disk_budget.is_namespace(top):
        return True
    if len(parts) != 2 or not disk_budget._BUCKET.match(parts[0]):
        return False
    name = p.name.split(".")[0]
    if len(name) == 64 and _HEX.match(name):
        return True
    return ".safetensors." in p.name and disk_budget.is_tmp(p.name)


def scan(
    root: Path,
    *,
    max_bytes: int | None = None,
    apply: bool = False,
    tmp_grace_s: float = TMP_GRACE_S,
    now: float | None = None,
    stale_days: float = 0.0,
) -> Report:
    """Check every cache file under ``root``; with ``apply`` remove the bad ones and trim to the cap."""
    now = time.time() if now is None else now
    rep = Report(root=str(root), applied=apply, cap_bytes=max_bytes)
    if not root.is_dir():
        return rep
    valid: list[tuple[float, int, Path]] = []
    from yunshu_engine.apc import disk_budget

    entries = disk_budget.scan_root(root)
    for e in entries:
        rep.namespaces[e.ns] = rep.namespaces.get(e.ns, 0) + e.size
    dead: dict[str, str] = {}  # namespace -> reason
    # a namespace without a single checkpoint left is in no entry: list the directories too
    names = set(rep.namespaces)
    names.update(d.name for d in disk_budget.namespaces(root))
    for ns in names:
        if ns == disk_budget.ROOT_NS or not disk_budget.removable_namespace(root / ns):
            continue
        reason = disk_budget.namespace_orphaned(root / ns)
        if reason is not None:
            dead[ns] = "dead-namespace"
        elif (
            stale_days > 0
            and now - disk_budget.namespace_last_used(root, ns, entries)
            >= stale_days * 86400
        ):
            dead[ns] = "stale-namespace"
    rep.stale_namespaces = sorted(dead)
    for e in entries:
        if e.ns in dead:
            rep.findings.append(Finding(str(e.path), dead[e.ns], e.size))
    for p in sorted(root.rglob("*")):
        if p.suffix == SUFFIX and disk_budget._ns_of(root, p) in dead:
            continue
        if not p.is_file() or p.is_symlink():
            continue
        if not _ours(root, p):
            rep.unrecognized += p.suffix == SUFFIX  # reported, never acted on
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        if disk_budget.is_tmp(p.name):
            if now - st.st_mtime >= tmp_grace_s:
                rep.findings.append(Finding(str(p), "tmp-orphan", st.st_size))
            continue
        if p.suffix != SUFFIX:
            continue
        apc = bool(_APC_NAME.match(p.stem))
        text = len(p.parent.name) == 1 and bool(_HEX.match(p.stem)) and not apc
        if not (apc or text):
            rep.unrecognized += 1
            continue
        rep.files += 1
        problem, meta = check_file(p)
        if problem is None and text:
            version = meta.get("yunshu_cache_version", "unknown")
            if version not in READABLE_TEXT_VERSIONS:
                problem = "old-format"
        if problem is not None:
            rep.findings.append(Finding(str(p), problem, st.st_size))
            continue
        rep.bytes += st.st_size
        valid.append((st.st_mtime, st.st_size, p))
    kept = rep.bytes
    if max_bytes is not None and max_bytes > 0 and kept > max_bytes:
        for _mtime, size, p in sorted(valid):  # oldest first
            if kept <= max_bytes:
                break
            rep.findings.append(Finding(str(p), "over-cap", size))
            kept -= size
    rep.kept_bytes = kept
    if apply:
        for f in rep.findings:
            try:
                os.unlink(f.path)
                rep.freed += f.bytes
            except OSError:
                pass
        import shutil

        for ns in dead:
            if disk_budget.removable_namespace(root / ns):
                shutil.rmtree(root / ns, ignore_errors=True)
    return rep
