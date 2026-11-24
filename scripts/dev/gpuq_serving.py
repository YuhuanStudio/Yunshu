"""Production-serving awareness for the GPU queue: the serving gate (idle windows, request counts) and free memory.

See the module docstring of gpuq.py ("Serving awareness") for the behaviour; this file holds the code.
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from gpuq_state import _read, _write, clock, paths

DEFAULT_RESERVE_GB = 16.0


def load_serving_config() -> dict:
    """Serving settings: $GPUQ_DIR/serving.json (re-read every loop) overridden by GPUQ_* env vars.

    Without URLs the gate is off and the queue behaves exactly as before."""
    cfg = _read(paths.root / "serving.json")
    env = os.environ
    if env.get("GPUQ_SERVING_URLS"):
        cfg["urls"] = [
            u.strip() for u in env["GPUQ_SERVING_URLS"].split(",") if u.strip()
        ]
    for key, var in (
        ("idle_start_s", "GPUQ_IDLE_START_S"),
        ("idle_resume_s", "GPUQ_IDLE_RESUME_S"),
        ("poll_s", "GPUQ_SERVING_POLL_S"),
        ("reserve_gb", "GPUQ_RESERVE_GB"),
    ):
        if env.get(var):
            cfg[key] = float(env[var])
    if env.get("GPUQ_SERVING_KEY"):
        cfg["api_key"] = env["GPUQ_SERVING_KEY"]
    if isinstance(cfg.get("urls"), str):
        cfg["urls"] = [cfg["urls"]]
    return cfg


def _fetch_busy(url: str, key: str | None, timeout: float = 2.0) -> bool:
    """True if the production server has active or queued requests. Reads counts only (never prompts).

    Connection refused = server down = nobody is being served = idle. Any other failure (timeout, 5xx, bad
    JSON) is treated as busy: an unresponsive server may well be mid-request, so fail closed."""
    req = urllib.request.Request(url.rstrip("/") + "/v1/yunshu/status")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            reqs = json.loads(r.read()).get("requests") or {}
        return int(reqs.get("active") or 0) > 0 or int(reqs.get("queued") or 0) > 0
    except urllib.error.URLError as e:
        return not isinstance(e.reason, ConnectionRefusedError)
    except ConnectionRefusedError:
        return False
    except Exception:  # noqa: BLE001 - unknown state counts as busy
        return True


class ServingGate:
    """Tracks whether every production server has been idle, and for how long."""

    def __init__(self, fetch=None) -> None:
        self.cfg: dict = {}
        self.cpu = None
        self.fetch = fetch or _fetch_busy
        self.idle_since: float | None = None

    def configure(self, cfg: dict) -> None:
        self.cfg = cfg
        if not self.enabled:
            self.idle_since = None

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("urls") or self.cfg.get("activity_files"))

    @property
    def poll_s(self) -> float:
        return float(self.cfg.get("poll_s", 1.0))

    @property
    def idle_start_s(self) -> float:
        return float(self.cfg.get("idle_start_s", 120.0))

    @property
    def idle_resume_s(self) -> float:
        return float(self.cfg.get("idle_resume_s", 30.0))

    @property
    def reserve_gb(self) -> float:
        return float(self.cfg.get("reserve_gb", DEFAULT_RESERVE_GB))

    def poll(self, now: float | None = None) -> bool:
        """Query every server; return True when any is busy."""
        now = clock.now() if now is None else now
        key = self.cfg.get("api_key")
        busy = False
        for url in self.cfg.get("urls", []):
            busy = self.fetch(url, key) or busy
        for filename in self.cfg.get("activity_files", []):
            try:
                activity = json.loads(Path(filename).read_text())
                busy = int(activity["active"]) > 0 or busy
                if activity.get("schema") != 1:
                    busy = True
            except (OSError, ValueError, KeyError, TypeError):
                busy = True  # missing / corrupt local handshake fails closed
        if busy:
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = now
        return busy

    def acknowledge(self, safe: bool) -> None:
        """Fresh ticket acknowledgement, only after research is observed stopped."""
        if not safe:
            return
        for filename in self.cfg.get("activity_files", []):
            try:
                activity = json.loads(Path(filename).read_text())
                if activity.get("schema") != 1 or not activity.get("ticket"):
                    continue
                _write(
                    Path(str(filename) + ".ack"),
                    {
                        "ticket": activity["ticket"],
                        "safe": True,
                        "updated": clock.now(),
                    },
                )
            except (OSError, ValueError, TypeError):
                pass

    @property
    def busy(self) -> bool:
        return self.enabled and self.idle_since is None

    def idle_for(self, now: float | None = None) -> float:
        if self.idle_since is None:
            return 0.0
        return (clock.now() if now is None else now) - self.idle_since

    def may_start(self, now: float | None = None) -> bool:
        return (not self.enabled) or self.idle_for(now) >= self.idle_start_s

    def may_resume(self, now: float | None = None) -> bool:
        return (not self.enabled) or self.idle_for(now) >= self.idle_resume_s


def free_memory_gb() -> float | None:
    """Memory a new job could use without squeezing the production server (GB), or None if unknown."""
    try:
        import psutil  # type: ignore[import-not-found,unused-ignore]

        return float(psutil.virtual_memory().available) / 1e9
    except Exception:  # noqa: BLE001
        pass
    try:
        out = subprocess.run(
            ["vm_stat"], capture_output=True, text=True, timeout=5, check=True
        ).stdout
        page, pages = 16384, 0
        for line in out.splitlines():
            if "page size of" in line:
                page = int(line.split("page size of")[1].split()[0])
            for k in (
                "Pages free",
                "Pages inactive",
                "Pages speculative",
                "Pages purgeable",
            ):
                if line.startswith(k):
                    pages += int(line.split(":")[1].strip().rstrip("."))
        return pages * page / 1e9
    except Exception:  # noqa: BLE001
        return None
