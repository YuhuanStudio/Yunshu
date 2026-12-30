"""Production-serving awareness for the GPU queue: the serving gate (idle windows, request counts) and free memory.

See the module docstring of gpuq.py ("Serving awareness") for the behaviour; this file holds the code.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from gpuq_state import _read, _write, clock, paths

DEFAULT_RESERVE_GB = 16.0


def timing_job(job: dict) -> bool:
    """A timing measurement (--quiet, or a '-speed' label): it waits for production to be idle of every request,
    worker agents' included, and the console must not poll one arm's engine meanwhile."""
    return bool(job.get("quiet")) or "-speed" in (job.get("label") or "")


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


def _foreground(reqs: dict, background: frozenset[str]) -> bool:
    """Active or queued work that is not only from ``background`` actors (worker agents' API keys).

    Without a background list, or when a row carries no actor, every request counts (fail closed)."""
    if int(reqs.get("queued") or 0) > 0:
        return True
    if not background:
        return int(reqs.get("active") or 0) > 0
    items = reqs.get("items")
    if not isinstance(items, list) or len(items) < int(reqs.get("active") or 0):
        return int(reqs.get("active") or 0) > 0
    return any(
        not isinstance(r, dict) or r.get("actor") not in background for r in items
    )


def _fetch_busy(
    url: str,
    key: str | None,
    timeout: float = 2.0,
    background: frozenset[str] = frozenset(),
    memory: dict | None = None,
) -> bool:
    """True if production has active or queued requests. Reads counts and memory counters (never prompts).

    ``background``: actors (``key:<id>``) whose requests do not count as serving (12-18: the RSI worker agents
    kept production busy all day, so p<0 jobs never started; the operator's own requests still pause jobs).

    Connection refused = server down = nobody is being served = idle. Any other failure (timeout, 5xx, bad
    JSON) is treated as busy: an unresponsive server may well be mid-request, so fail closed."""
    req = urllib.request.Request(url.rstrip("/") + "/v1/yunshu/status")
    req.add_header("X-Yunshu-Internal", "1")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    if memory is not None:
        memory.clear()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status = json.loads(r.read())
        reqs = status.get("requests") or {}
        if memory is not None:
            memory.update(status.get("memory") or {})
        if background:
            busy_all = (
                int(reqs.get("active") or 0) > 0 or int(reqs.get("queued") or 0) > 0
            )
            return busy_all, _foreground(reqs, background)
        return _foreground(reqs, background)
    except urllib.error.URLError as e:
        return not isinstance(e.reason, ConnectionRefusedError)
    except ConnectionRefusedError:
        return False
    except Exception:  # noqa: BLE001 - unknown state counts as busy
        return True


def _fetch_off(url: str, key: str | None, timeout: float = 2.0) -> bool:
    """True when this production server gives the machine away: paused for maintenance (a speed window) or not running at all.
    Anything unclear is False."""
    req = urllib.request.Request(url.rstrip("/") + "/v1/yunshu/maintenance")
    req.add_header("X-Yunshu-Internal", "1")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return bool(json.loads(r.read()).get("paused"))
    except urllib.error.URLError as e:
        return isinstance(e.reason, ConnectionRefusedError)
    except Exception:  # noqa: BLE001 - unknown state: no window
        return False


OFF_CACHE_S = 5.0


class ServingGate:
    """Tracks whether every production server has been idle, and for how long."""

    def __init__(self, fetch=None) -> None:
        self.cfg: dict = {}
        self.cpu = None
        self.fetch = fetch or _fetch_busy
        self.fetch_off = _fetch_off
        self._memory: dict[str, dict] = {}
        self._off: tuple[float, bool] = (float("-inf"), False)
        self.idle_since: float | None = None
        # idle clock that ignores the background actors (worker agents); equals idle_since without a list
        self.fg_idle_since: float | None = None

    def configure(self, cfg: dict) -> None:
        self.cfg = cfg
        if not self.enabled:
            self.idle_since = None
            self.fg_idle_since = None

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

    @property
    def memory_capacity_gb(self) -> float | None:
        """Approximate upper bound beside production, from the status polls already made.

        Ignore other apps and allow the allocator cache to return; the rest of the
        serving processes' footprints stays resident. Only ordering uses this
        bound: admission still asks the server's ledger (or current free memory).
        Missing or unreadable figures leave the ordinary bounded hold in place.
        """
        urls = self.cfg.get("urls") or []
        if not urls or self.cfg.get("activity_files"):
            return None
        totals, footprints = [], []
        for url in dict.fromkeys(urls):
            sample = self._memory.get(url, {})
            try:
                total = float(sample["total_bytes"])
                footprint = float(sample["footprint_bytes"])
                cache = float(sample.get("cache_bytes", 0))
            except (KeyError, ValueError, TypeError):
                return None
            if (
                not all(math.isfinite(x) and x >= 0 for x in (total, footprint, cache))
                or total == 0
            ):
                return None
            totals.append(total)
            footprints.append(max(0.0, footprint - cache))
        return max(0.0, (min(totals) - sum(footprints)) / 1e9 - self.reserve_gb)

    def poll(self, now: float | None = None) -> bool:
        """Query every server; return True when any is busy."""
        now = clock.now() if now is None else now
        key = self.cfg.get("api_key")
        busy = False
        bg = frozenset(self.cfg.get("background_actors") or ())
        fg_busy = False
        memory: dict[str, dict] = {}
        for url in self.cfg.get("urls", []):
            # The built-in fetch already reads these counters in the status JSON;
            # collect them without another request or changing injected fetchers.
            extra = (
                {"memory": memory.setdefault(url, {})}
                if self.fetch is _fetch_busy
                else {}
            )
            if bg:
                r = self.fetch(url, key, background=bg, **extra)
                b_all, b_fg = r if isinstance(r, tuple) else (r, r)
            else:
                b_all = b_fg = bool(self.fetch(url, key, **extra))
            busy = b_all or busy
            fg_busy = b_fg or fg_busy
        self._memory = memory
        for filename in self.cfg.get("activity_files", []):
            try:
                activity = json.loads(Path(filename).read_text())
                busy = int(activity["active"]) > 0 or busy
                if activity.get("schema") != 1:
                    busy = True
            except (OSError, ValueError, KeyError, TypeError):
                busy = True  # missing / corrupt local handshake fails closed
            fg_busy = (
                fg_busy or busy
            )  # local handshakes carry no actor: they always count
        if busy:
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = now
        if fg_busy:
            self.fg_idle_since = None
        elif self.fg_idle_since is None:
            self.fg_idle_since = now
        return busy

    def production_off(self, now: float | None = None) -> bool:
        """Every production server is paused or down (asked at most every OFF_CACHE_S; only the admission of a window job asks)."""
        now = clock.now() if now is None else now
        urls = self.cfg.get("urls") or []
        if not 0 <= now - self._off[0] < OFF_CACHE_S:
            key = self.cfg.get("api_key")
            self._off = (now, bool(urls) and all(self.fetch_off(u, key) for u in urls))
        return self._off[1]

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

    # ``strict``: count every request (timing jobs: a worker agent's decode beside a measurement corrupts it).
    # Non-strict: requests from ``background_actors`` do not count (12-18: the RSI agents kept production busy
    # all day and p<0 jobs never started); without that list both clocks are the same.
    def is_busy(self, strict: bool = True) -> bool:
        return (
            self.enabled and (self.idle_since if strict else self.fg_idle_since) is None
        )

    @property
    def busy(self) -> bool:
        return self.is_busy(True)

    def idle_for(self, now: float | None = None, strict: bool = True) -> float:
        since = self.idle_since if strict else self.fg_idle_since
        if since is None:
            return 0.0
        return (clock.now() if now is None else now) - since

    def may_start(self, now: float | None = None, strict: bool = True) -> bool:
        return (not self.enabled) or self.idle_for(now, strict) >= self.idle_start_s

    def may_resume(self, now: float | None = None, strict: bool = True) -> bool:
        return (not self.enabled) or self.idle_for(now, strict) >= self.idle_resume_s


def free_memory_gb() -> float | None:
    """Memory a new job could use without squeezing the production server (GB), or None if unknown.

    Free, file-backed (speculative pages are among them) and purgeable pages. Not the inactive ones, which psutil's
    ``available`` counts: an idle server's model is inactive memory, and a job that took that room had it compressed;
    the next chat then waited 16 s for its first token."""
    try:
        out = subprocess.run(
            ["vm_stat"], capture_output=True, text=True, timeout=5, check=True
        ).stdout
        page, pages = 16384, 0
        for line in out.splitlines():
            if "page size of" in line:
                page = int(line.split("page size of")[1].split()[0])
            for k in ("Pages free", "File-backed pages", "Pages purgeable"):
                if line.startswith(k):
                    pages += int(line.split(":")[1].strip().rstrip("."))
        return pages * page / 1e9
    except Exception:  # noqa: BLE001
        return None
