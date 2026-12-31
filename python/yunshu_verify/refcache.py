"""Reference cache for teacher-forced captures: a deterministic key and a small atomic store (pure Python, no MLX).

A reference is stored once per (model identity, main sha, device class, prompt set, settings) under ``ROOT``;
the key never depends on wall time or dict order. Nothing here touches the disk at import time.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from . import paths

ROOT = paths.KLD_CACHE / "ref"
RECORD_NAME = "record.json"
_UUID_LIKE = re.compile(r"[0-9a-f]{8}-?[0-9a-f]{4}")
_NONCE_MARK = "[session "
_BRAND = re.compile(r"Apple (M\d+)")
_GENERATION = re.compile(r"\b(M\d+)\b")


def device_class() -> str:
    """Return ``m5``-style class from machdep.cpu.brand_string, ``unknown`` otherwise; never raises."""
    try:
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
    except Exception:
        return "unknown"
    if not isinstance(out, str):
        return "unknown"
    m = _BRAND.search(out) or _GENERATION.search(out)
    return m.group(1).lower() if m else "unknown"


def device_exact() -> str:
    """The exact machine of a measurement: chip brand, RAM and core count (``m5`` alone also covers an M5 Pro, Max and Ultra of any RAM
    size, which measure differently); never raises."""

    def sysctl(name: str) -> str:
        try:
            out = subprocess.run(
                ["sysctl", "-n", name],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            ).stdout
        except Exception:
            return "?"
        return out.strip() if isinstance(out, str) and out.strip() else "?"

    brand = sysctl("machdep.cpu.brand_string")
    return f"{device_class()}|{brand}|{sysctl('hw.memsize')}|{sysctl('hw.ncpu')}"


_RUNTIME_PROBE = (
    "import importlib.metadata as m, json\n"
    "out = {}\n"
    "for n in ('mlx', 'mlx-metal', 'mlx-lm', 'mlx-vlm'):\n"
    "    try:\n"
    "        d = m.distribution(n)\n"
    "    except m.PackageNotFoundError:\n"
    "        continue\n"
    "    v = d.version\n"
    "    u = d.read_text('direct_url.json')\n"
    "    if u:\n"
    "        try:\n"
    "            v += '@' + (json.loads(u).get('vcs_info') or {}).get('commit_id', '')\n"
    "        except ValueError:\n"
    "            pass\n"
    "    out[n] = v\n"
    "print(json.dumps(out, sort_keys=True))\n"
)
_RUNTIME_CACHE: dict[str, str] = {}


def runtime_id(python: str | None = None) -> str:
    """The MLX stack an interpreter would run (mlx, mlx-metal, mlx-lm, mlx-vlm versions, plus the git commit of a source install),
    read from the package metadata WITHOUT importing MLX. Part of every reference/base cache key: a result computed on MLX 0.32.4 must
    not stand in for a run on MLX main. An unreadable stack is 'unknown:<reason>', which never matches a real one."""
    import subprocess
    import sys

    py = python or sys.executable
    if py not in _RUNTIME_CACHE:
        try:
            r = subprocess.run(
                [py, "-I", "-c", _RUNTIME_PROBE],
                capture_output=True,
                text=True,
                timeout=60,
            )
            _RUNTIME_CACHE[py] = (
                r.stdout.strip()
                if r.returncode == 0 and r.stdout.strip()
                else f"unknown:rc{r.returncode}"
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            _RUNTIME_CACHE[py] = f"unknown:{type(e).__name__}"
    return _RUNTIME_CACHE[py]


TREE_PATHS = (
    "python/yunshu_engine",
    "python/yunshu_kv",
    "python/yunshu_verify",
    "uv.lock",
    "pyproject.toml",
)

# Quality captures run the arm's serving packages, but use the submitting
# tool's capture hooks. Judge, queue and report commits are not engine changes.
CAPTURE_TREE_PATHS = (
    "python/yunshu_engine",
    "python/yunshu_kv",  # older arms may still ship this package
    "python/yunshu_gateway",
    "python/yunshu_cli",
    "python/yunshu_common",
    "uv.lock",
    "pyproject.toml",
)


def capture_tree_id(tree: str | Path) -> str | None:
    """Serving source content, including relevant dirty edits and untracked files.

    Unlike an arm's commit id, a report-only commit or dirty judge leaves this
    unchanged. Never cache by commit: a working-tree engine edit matters too.
    Missing/non-git or unreadable trees fall back to the caller's arm identity.
    """
    root = Path(tree)
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
                "--",
                *CAPTURE_TREE_PATHS,
            ],
            capture_output=True,
            timeout=30,
        )
        if (
            result.returncode
            or not result.stdout
            or not (root / "python/yunshu_engine").is_dir()
        ):
            return None
        h = hashlib.sha256()
        for name in sorted(set(result.stdout.split(b"\0")) - {b""}):
            path = root / os.fsdecode(name)
            h.update(name + b"\0")
            if not path.exists() and not path.is_symlink():
                h.update(b"deleted\0")
            else:
                h.update(hashlib.sha256(path.read_bytes()).digest())
        return "capture-tree:" + h.hexdigest()[:20]
    except (OSError, subprocess.SubprocessError):
        return None


def tree_id(tree: str | Path) -> str | None:
    """Identity of what a clean checkout serves and measures with: the git hashes of the engine, kv and verify sources and the lock files.
    Two commits that differ only in docs, tests or scripts share it, so a base measured on one is a hit for the other; None for a dirty or
    non-git tree or one that lacks a path (the caller then keys by commit)."""

    def git(*a: str) -> str | None:
        r = subprocess.run(["git", "-C", str(tree), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    if (
        not Path(tree).is_dir()
        or git("status", "--porcelain", "--untracked-files=no") != ""
    ):
        return None
    parts = []
    for p in TREE_PATHS:
        h = git("rev-parse", f"HEAD:{p}")
        if not h:
            return None
        parts.append(f"{p}={h}")
    return "tree:" + hashlib.sha256("\n".join(parts).encode()).hexdigest()[:20]


def key(
    *,
    model_identity: str,
    main_sha: str,
    device: str,
    prompt_set_sha: str,
    settings: dict,
    runtime: str,
) -> str:
    """Return the first 24 hex chars of sha256 over the canonical JSON of the six inputs (``runtime``: ``runtime_id`` of the base arm)."""
    if not all(isinstance(v, str) for v in settings.values()):
        raise ValueError("settings values must be strings")
    canon = json.dumps(
        {
            "model_identity": model_identity,
            "main_sha": main_sha,
            "device": device,
            "prompt_set_sha": prompt_set_sha,
            "settings": settings,
            "runtime": runtime,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:24]


def prompt_set_sha(prompts: list[str]) -> str:
    """Return sha256 of the JSON list of prompts; reject prompts that carry a nonce (cached prompts are nonce-free)."""
    for p in prompts:
        if _UUID_LIKE.search(p) or _NONCE_MARK in p:
            raise ValueError(
                "cached prompts must be nonce-free (UUID-like or '[session ' found)"
            )
    return hashlib.sha256(
        json.dumps(list(prompts), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def path(root: str | Path, k: str) -> Path:
    """Return the entry directory ``root/k[:2]/k``."""
    return Path(root) / k[:2] / k


def put(root: str | Path, k: str, record: dict) -> Path:
    """Atomically write ``record.json`` (temp file in the same directory, then os.replace); return its path."""
    d = path(root, k)
    d.mkdir(parents=True, exist_ok=True)
    dest = d / RECORD_NAME
    body = json.dumps({"key": k, "created": time.time(), **record}, ensure_ascii=True)
    fd, tmp = tempfile.mkstemp(dir=str(d), prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return dest


def get(root: str | Path, k: str) -> dict | None:
    """Return the stored record, or None when absent or unreadable JSON; never raises."""
    try:
        data: Any = json.loads(
            (path(root, k) / RECORD_NAME).read_text(encoding="utf-8")
        )
    except Exception:
        return None
    return data if isinstance(data, dict) else None
