"""The base arm of a refequiv, kept: a candidate re-uses the measured base instead of loading and timing the same tree again.

What is stored is exactly what ``runner.compare`` reads from the base side: the worker's ready record (dispatch traces, call counts,
settings) and its timing runs, plus the base-vs-base control runs that give the process spread. The key names everything that can change
those numbers: the base tree's serving sources (the git tree hashes of ``python/yunshu_engine`` and ``python/yunshu_kv``, the lock and
project files; a tree that is not a clean git checkout has no key), the refequiv tool's own sources, the checkpoint, the settings, the mode and
its sizes, and the trace interposer. A cached base is used only to *confirm*: when the verdict against it is not PASS the caller re-runs
the live measurement (the machine may have drifted since the base was timed), so a cache never turns a failure or an unclear result into a pass.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

from .. import paths

TTL_S = 48 * 3600
SERVING_PATHS = (
    "python/yunshu_engine",
    "python/yunshu_kv",
    "uv.lock",
    "pyproject.toml",
)


def _git(tree: str, *args: str) -> str | None:
    r = subprocess.run(["git", "-C", tree, *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def tree_serving_id(tree: str) -> str | None:
    """Hash of the serving sources of a clean git checkout, else None (no caching of a dirty or non-git tree)."""
    if (
        not Path(tree).is_dir()
        or _git(tree, "status", "--porcelain", "--untracked-files=no") != ""
    ):
        return None
    parts = []
    for p in SERVING_PATHS:
        h = _git(tree, "rev-parse", f"HEAD:{p}")
        if h is None:
            return None
        parts.append(f"{p}={h}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _file_sig(p: Path) -> str:
    try:
        st = p.stat()
        return f"{p.name}:{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        return f"{p.name}:missing"


def _model_sig(model: str) -> str:
    d = Path(model)
    shards = sorted(d.glob("*.safetensors")) if d.is_dir() else []
    return f"{d.name}:{sum(s.stat().st_size for s in shards)}:{len(shards)}:{_file_sig(d / 'config.json')}"


def _tool_sig() -> str:
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def key(
    base_tree: str,
    model: str,
    mode: str,
    ctx: int,
    reps: int,
    steps: int,
    prefill_nth: int,
    base_env: dict | None,
    dylib: str,
    serial: bool,
) -> str | None:
    tid = tree_serving_id(base_tree)
    if tid is None:
        return None
    blob = json.dumps(
        [
            tid,
            _model_sig(model),
            mode,
            ctx,
            reps,
            steps,
            prefill_nth,
            sorted((base_env or {}).items()),
            _file_sig(Path(dylib)),
            serial,
            _tool_sig(),
        ],
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


class BaseCache:
    def __init__(self, root: Path | None = None, ttl_s: float = TTL_S, now=time.time):
        self.root = root or paths.RESULTS / "refequiv-cache"
        self.ttl_s, self.now = ttl_s, now

    def _path(self, k: str) -> Path:
        return self.root / f"{k}.json"

    def load(self, k: str | None) -> dict | None:
        if k is None:
            return None
        try:
            d = json.loads(self._path(k).read_text())
        except (OSError, ValueError):
            return None
        if self.now() - d.get("stored", 0) > self.ttl_s:
            return None
        return d if all(x in d for x in ("ready", "runs", "proc_runs")) else None

    def store(
        self, k: str | None, ready: dict, runs: list, proc_runs: tuple[list, list]
    ) -> None:
        if k is None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self._path(k).with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "stored": self.now(),
                    "ready": ready,
                    "runs": runs,
                    "proc_runs": list(proc_runs),
                }
            )
        )
        tmp.replace(self._path(k))
