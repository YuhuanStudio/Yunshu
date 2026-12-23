"""Locate srt and build its settings for one container (pure functions, unit-testable without srt)."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from yunshu_engine import settings
from yunshu_engine.paths import private_media_paths

MIN_NODE = (22, 12)

# Allowed names may not resolve to these (srt already blocks loopback / link-local / own addresses).
PRIVATE_RANGES = [
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "100.64.0.0/10",
    "fc00::/7",
]

# Reads are an allowlist: everything is denied, then only the container, the request's own files, the interpreter's
# prefix and these read-only system roots (executables, frameworks, dyld cache, timezone data, devices) are allowed
# back. Other users' areas, /private/tmp, /private/var/folders, /opt, /Applications stay unreadable to model-written code.
DENY_READ_ROOTS = ["/"]
SYSTEM_READ_ROOTS = [
    "/usr",
    "/bin",
    "/sbin",
    "/System",
    "/Library",
    "/dev",
    "/etc",
    "/private/etc",
    "/private/var/db",
    "/var/db",
]


@dataclass(frozen=True)
class SrtInfo:
    node: str
    cli: str
    version: str = ""
    problem: str = ""

    def argv(self, settings: Path, inner: list[str]) -> list[str]:
        return [
            self.node,
            self.cli,
            "--settings",
            str(settings),
            "-c",
            shlex.join(inner),
        ]


_NODE_VERSIONS: dict[tuple[str, float], tuple[int, ...] | None] = {}


def _node_version(node: str) -> tuple[int, ...] | None:
    try:
        key = (node, os.stat(node).st_mtime)
    except OSError:
        return None
    if key not in _NODE_VERSIONS:
        _NODE_VERSIONS[key] = _probe_node(node)
    return _NODE_VERSIONS[key]


def _probe_node(node: str) -> tuple[int, ...] | None:
    try:
        out = subprocess.run(
            [node, "--version"], capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.match(r"v(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


@functools.lru_cache(maxsize=1)
def _nested_sandbox() -> bool:
    """True on macOS when a sandbox profile cannot be applied from here: this process already runs inside one
    (sandbox-exec is refused with EPERM) and srt, which is built on sandbox-exec, cannot start."""
    exe = shutil.which("sandbox-exec")
    if sys.platform != "darwin" or exe is None:
        return False
    try:
        r = subprocess.run(
            [exe, "-p", "(version 1)(allow default)", "/usr/bin/true"],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode != 0 and b"sandbox_apply" in r.stderr


def find_srt() -> SrtInfo | None:
    """The srt CLI on PATH (or under ~/.yunshu/srt), with a Node new enough to run it. None when absent;
    an ``SrtInfo`` with ``problem`` set when srt exists but cannot run."""
    srt = shutil.which("srt")
    if srt is None:
        cand = settings.state_dir() / "srt" / "node_modules" / ".bin" / "srt"
        srt = str(cand) if cand.exists() else None
    if srt is None:
        return None
    cli = str(Path(srt).resolve())
    node = shutil.which("node")
    if node is None:
        cand = Path(srt).parent / "node"
        node = str(cand) if cand.exists() else None
    if node is None:
        return SrtInfo("", cli, problem="Node.js (>= 22.12) was not found on PATH")
    v = _node_version(node)
    if v is None or v < MIN_NODE:
        return SrtInfo(
            node,
            cli,
            problem=f"Node {'.'.join(map(str, v)) if v else '?'} is too old (srt needs >= 22.12)",
        )
    if _nested_sandbox():
        return SrtInfo(
            node,
            cli,
            problem="this process already runs inside a macOS sandbox, so srt (sandbox-exec) cannot apply its profile",
        )
    version = ""
    pkg = Path(cli).parent.parent / "package.json"
    with contextlib.suppress(OSError, ValueError):
        version = json.loads(pkg.read_text()).get("version", "")
    return SrtInfo(node, cli, version=version)


def interpreter_prefixes() -> list[str]:
    """Directories the sandboxed Python needs to read: the base (non-venv) interpreter prefix."""
    return sorted({sys.base_prefix, sys.base_exec_prefix})


def parse_allowlist(value: str | None) -> list[str]:
    return [h.strip() for h in (value or "").split(",") if h.strip()]


_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_HOST_PATTERN = re.compile(rf"^(?:\*\.)?{_LABEL}(?:\.{_LABEL})*(?::[0-9]{{1,5}})?$")


def valid_host_pattern(entry: str) -> bool:
    """Is ``entry`` a hostname (``example.com``, ``*.example.com``) with an optional ``:port``, and nothing else? No path,
    scheme, userinfo, whitespace or second wildcard: the string reaches srt's settings as it is."""
    e = entry.strip().lower()
    if not _HOST_PATTERN.match(e):
        return False
    port = e.rpartition(":")[2] if ":" in e else ""
    return not port or 0 < int(port) < 65536


def host_allowed(host: str, patterns: list[str]) -> bool:
    """Is ``host`` (a name or ``*.name`` pattern, optional ``:port``) covered by one of ``patterns``?

    The sandbox network allowlist uses srt's own syntax: an exact name, or ``*.name`` for subdomains,
    each optionally pinned to a port. That differs on purpose from ``netguard.domain_matches`` (Anthropic
    web_fetch domain filters): there a bare ``example.com`` already covers its subdomains, no
    wildcard or port exists, and an entry with a path matches by host only.
    """
    h = host.strip().lower()
    if not h or not valid_host_pattern(h):
        return False
    for p in patterns:
        p = p.strip().lower()
        if not valid_host_pattern(p):
            continue  # a malformed entry never matches anything
        if p == h:
            return True
        if p.startswith("*.") and not h.startswith("*."):
            if h.split(":")[0].endswith(p[1:].split(":")[0]) and (
                ":" not in p or h.endswith(":" + p.rsplit(":", 1)[1])
            ):
                return True
        if h.startswith("*.") and p == h:
            return True
    return False


def _readable_state_dir(roots: list[str]) -> list[str]:
    state = settings.state_dir().resolve()
    return [str(state)] if any(state.is_relative_to(r) for r in roots) else []


def build_settings(
    container_dir: Path,
    *,
    network_allow: list[str] | None = None,
    read_extra: list[str] | None = None,
) -> dict:
    """srt settings for one container.

    * writes: only the container directory (work/, home/, tmp/ and per-call out/ live in it);
    * reads: an allowlist. Everything is denied, then only this container, the request's files
      (``read_extra``), the Python prefix and the read-only system roots are allowed back, so the
      user's home (keys, ``~/.yunshu``), other volumes, the shared temp dirs and other containers
      cannot be read;
    * network: none unless hosts are listed; loopback is never reachable (``allowLocalBinding``
      false), and allowed names cannot resolve into private ranges.
    """
    allow_read = [
        str(container_dir),
        *SYSTEM_READ_ROOTS,
        *interpreter_prefixes(),
        *(read_extra or []),
    ]
    return {
        "network": {
            "allowedDomains": [
                h for h in (network_allow or []) if valid_host_pattern(h)
            ],
            "deniedDomains": [],
            "deniedResolvedAddresses": list(PRIVATE_RANGES),
            "allowLocalBinding": False,
        },
        "filesystem": {
            # the shared root too, whatever the user set it to: other containers stay unreadable
            # decoded request media (other requests' images / audio / video) live in the system
            # temp dir, which is otherwise readable: they get a private directory that is denied
            "denyRead": [
                *DENY_READ_ROOTS,
                str(container_dir.parent),
                # keys and config: already denied by "/" unless they were put inside a readable root
                *_readable_state_dir([*SYSTEM_READ_ROOTS, *interpreter_prefixes()]),
                *private_media_paths(),
            ],
            "allowRead": allow_read,
            "allowWrite": [str(container_dir)],
            "denyWrite": [],
        },
    }
