"""The console process watches the engine: one cheap read a second, recorded.

Each tick reads ``GET /v1/yunshu/status`` (live counters; the engine builds it in well under a
millisecond) and ``GET /v1/yunshu/requests/recent?after_seq=`` (finished requests since the last
cursor), and about every 5 s the host telemetry. Nothing else is asked of the engine, and nothing
runs on its generation thread: every read is an ordinary HTTP request the engine answers on its
event loop, the same ones the web console makes.

What is recorded:

* a metrics row per tick (``FIELDS``), only while the engine answers; a span with no rows *is* the
  outage, and ``store.read`` reports it as a gap instead of interpolating;
* the finished requests, by cursor ``(boot_id, seq)``: the first read after the console starts
  takes everything still in the engine's ring, later reads only what is new, and a changed
  ``boot_id`` (the engine restarted) starts the sequence over, so none is skipped or repeated
  (rows are keyed by ``(t, request_id)``, so even a replay writes nothing twice);
* events: engine unreachable / reachable again (with how long it was away), engine restarted,
  a model loaded / unloaded, a model that failed to load.

Request rows carry metadata only. The engine's finished-request entries hold no prompt or output
text in the first place, and :func:`yunshu_console.store.request_row` drops anything not on its
whitelist.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
import math
import time
from typing import Any, cast

import httpx

from yunshu_common.stats import LOCAL_HOSTS, finite_number, percentile

from .store import HistoryStore

logger = logging.getLogger(__name__)

FIELDS = (
    "footprint_gb",
    "footprint_slope_gib_h",
    "error_rate",
    "active_gb",
    "cache_gb",
    "peak_gb",
    "pressure",
    "rss_gb",
    "requests_active",
    "queued",
    "decode_tps",
    "prefill_tps",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "prompt_tokens_per_s",
    "completion_tokens_per_s",
    "cached_tokens_per_s",
    # host telemetry (only while the engine's YUNSHU_TELEMETRY is on; null otherwise)
    "gpu_w",
    "package_w",
    "gpu_mhz",
    "gpu_active",
    "die_c",
)
GIB = 1024**3


def memory_gib(memory: dict, name: str) -> float | None:
    """Binary GB of ``active`` / ``cache`` / ``peak`` from /status: exact bytes when the engine
    sends them, else its decimal ``*_gb`` converted once."""
    b = finite_number(memory.get(f"{name}_bytes"))
    if b is not None:
        return round(b / GIB, 3)
    g = finite_number(memory.get(f"{name}_gb"))
    return None if g is None else round(g * 1e9 / GIB, 3)


def row_from_status(status: dict, window: list[dict]) -> dict[str, float | None]:
    """One metrics row from a /status payload and the requests finished in the last 60 s.

    The token rates and TTFT are the text engine's: a finished embedding / speech / image request is not in them."""
    window = [e for e in window if e.get("modality") in (None, "text")]
    row: dict[str, float | None] = dict.fromkeys(FIELDS)
    memory = status.get("memory") or {}
    row["active_gb"] = memory_gib(memory, "active")
    row["cache_gb"] = memory_gib(memory, "cache")
    row["peak_gb"] = memory_gib(memory, "peak")
    row["pressure"] = finite_number(memory.get("pressure"))
    reqs = status.get("requests") or {}
    row["requests_active"] = finite_number(reqs.get("active"))
    row["queued"] = finite_number(reqs.get("queued"))
    items = reqs.get("items") or []
    live = finite_number((status.get("throughput") or {}).get("live_decode_tps"))
    decode = [
        v
        for i in items
        if i.get("phase") == "decode"
        and (v := finite_number(i.get("tokens_per_second"))) is not None
    ]
    prefill = [
        v
        for i in items
        if i.get("phase") == "prefill"
        and (v := finite_number(i.get("tokens_per_second"))) is not None
    ]
    # One rule for idle: while the engine answers, the aggregate rate is 0 when nothing is decoding
    # (or prefilling), a measurement, never "unknown". A gap means the engine did not answer.
    row["decode_tps"] = (
        live if live is not None else (round(sum(decode), 1) if decode else 0.0)
    )
    row["prefill_tps"] = round(sum(prefill), 1) if prefill else 0.0
    # as the engine's own history: background requests queue on purpose and internal probes are not traffic
    ttfts = [
        t
        for e in window
        if e.get("class") != "background"
        and not e.get("internal")
        and (t := finite_number(e.get("ttft_ms"))) is not None
    ]
    row["ttft_p50_ms"] = percentile(ttfts, 0.5)
    row["ttft_p95_ms"] = percentile(ttfts, 0.95)
    if window:
        row["prompt_tokens_per_s"] = round(
            sum(finite_number(e.get("prompt_tokens")) or 0 for e in window) / 60, 2
        )
        row["completion_tokens_per_s"] = round(
            sum(finite_number(e.get("completion_tokens")) or 0 for e in window) / 60, 2
        )
        row["cached_tokens_per_s"] = round(
            sum(finite_number(e.get("cached_tokens")) or 0 for e in window) / 60, 2
        )
    return row


def model_rows_from_status(status: dict) -> dict[str, dict[str, float | None]]:
    """Per loaded model: requests in the engine's window, in flight, memory in GiB (the per-model chart's series)."""
    out: dict[str, dict[str, float | None]] = {}
    for m in status.get("models") or []:
        if not isinstance(m, dict) or not m.get("loaded") or not m.get("id"):
            continue
        act = m.get("activity") or {}
        mem = (m.get("memory") or {}).get("total_bytes")
        if mem is None:
            mem = m.get("size_bytes")
        out[str(m["id"])] = {
            "requests": finite_number(act.get("requests")),
            "active": finite_number(act.get("active")),
            "mem_gb": None
            if finite_number(mem) is None
            else round(cast(float, finite_number(mem)) / GIB, 3),
        }
    return out


def telemetry_fields(host: dict) -> dict[str, float | None]:
    t = (host or {}).get("telemetry") or {}
    watts, gpu, temp = (
        t.get("watts") or {},
        t.get("gpu") or {},
        t.get("temperature") or {},
    )
    return {
        "gpu_w": finite_number(watts.get("gpu")),
        "package_w": finite_number(watts.get("reported_domains_sum")),
        "gpu_mhz": finite_number(gpu.get("frequency_mhz")),
        "gpu_active": finite_number(gpu.get("active_residency_ratio")),
        "die_c": finite_number(temp.get("die_max_c")),
    }


class Poller:
    """Reads the engine on a fixed cadence and records it. ``tick`` is one read (the tests call it
    directly with a fake transport); ``run`` loops until cancelled."""

    def __init__(
        self,
        engine_url: str,
        store: HistoryStore | None,
        *,
        token: Any = None,  # a string, or callable(engine url, path)
        interval_s: float = 1.0,
        client: httpx.AsyncClient | None = None,
        clock=time.time,
        pause=None,
    ) -> None:
        self.pause = pause
        self.engine_url = engine_url.rstrip("/")
        self.store = store
        self.interval_s = max(0.25, float(interval_s))
        self.token = token
        self._clock = clock
        self._client = client or httpx.AsyncClient(
            base_url=self.engine_url, timeout=httpx.Timeout(2.0, connect=1.5)
        )
        self._owns_client = client is None
        # connection state
        self.up: bool | None = None  # None until the first answer or failure
        self.since: float | None = None  # when the current state began
        self.last_ok: float | None = None
        self.last_error: str | None = None
        self.error_status: int | None = None
        self.engine: dict[str, Any] = {}
        # request cursor (boot_id, seq)
        self.boot_id: str | None = None
        self.seq: int | None = None
        self.requests_recorded = 0
        self.limited = (
            False  # the engine shows this credential only part of its history
        )
        # finished requests the engine's ring dropped before this poller read them
        self.requests_missed = 0
        self._window: collections.deque[dict] = collections.deque()
        self._host: dict[str, float | None] = dict.fromkeys(FIELDS[-5:])
        self._host_at = 0.0
        self._needs_key: set[str] = set()  # routes a keyless read was refused
        self._models: dict[str, bool] = {}
        self._load_error: str | None = None
        self._pid: int | None = None
        self._uptime: float | None = None
        self.ticks = 0
        # The address the console process itself listens on (set by the command line).
        self.bind_host: str | None = None
        self.errors = 0
        self.watch = DeploymentWatch()
        self.engine_started: float | None = (
            None  # when the engine being read started (wall clock)
        )

    def retarget(self, url: str) -> None:
        """Follow another engine (``--engine auto``): the next tick reads ``url`` with fresh state, so
        its requests and metrics are never mixed with the previous engine's cursor or baseline."""
        url = url.rstrip("/")
        if url == self.engine_url:
            return
        if self.store is not None:
            self.store.add_event(
                self._clock(), "engine_switched", {"from": self.engine_url, "to": url}
            )
        self.engine_url = url
        self._client.base_url = httpx.URL(url)
        self.up = self.since = self.last_ok = None
        self.last_error = self.error_status = None
        self.engine = {}
        self.boot_id = self.seq = None
        self._window.clear()
        self._models = {}
        self._load_error = self._pid = self._uptime = None
        self._host_at = 0.0
        self._needs_key.clear()
        self.engine_started = None
        self.watch = DeploymentWatch()

    # ── http ────────────────────────────────────────────────────────────
    def _headers(self, path: str) -> dict[str, str]:
        token = (
            self.token(self.engine_url, path) if callable(self.token) else self.token
        )
        headers = {"X-Yunshu-Internal": "1"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    async def _get(self, path: str, **params: Any) -> Any:
        """Read one engine route. An engine on this Mac answers its operator without a key, and a configured key can
        have fewer rights than that (an inference key is refused the host telemetry): the key is used where the
        engine asks for one."""
        headers = self._headers(path)
        keyed = "Authorization" in headers
        if keyed and self._on_this_mac() and path not in self._needs_key:
            response = await self._client.get(
                path,
                params=params or None,
                headers={k: v for k, v in headers.items() if k != "Authorization"},
            )
            if response.status_code not in (401, 403):
                response.raise_for_status()
                return response.json()
            self._needs_key.add(path)
        response = await self._client.get(path, params=params or None, headers=headers)
        response.raise_for_status()
        return response.json()

    def _on_this_mac(self) -> bool:
        from yunshu_gateway.net.loopback import is_loopback_peer

        host = httpx.URL(self.engine_url).host
        return host == "localhost" or is_loopback_peer(host)

    # ── one read ────────────────────────────────────────────────────────
    async def tick(self) -> None:
        now = self._clock()
        self.ticks += 1
        target = self.engine_url
        try:
            status = await self._get("/v1/yunshu/status")
            if target != self.engine_url:  # switched while the read was in flight
                return
            self._note_view(now, status)
        except httpx.HTTPStatusError as exc:
            self._down(
                now, f"HTTP {exc.response.status_code}", exc.response.status_code
            )
            return
        except (httpx.HTTPError, ValueError, OSError) as exc:
            self._down(now, type(exc).__name__, None)
            return
        self._reachable(now, status)
        # nothing finished since the last read: the second request would answer an empty page
        if self.seq is None or (status.get("boot_id"), status.get("requests_seq")) != (
            self.boot_id,
            self.seq,
        ):
            await self._take_requests(now)
        if target != self.engine_url:
            return
        self._trim_window(now)
        row = row_from_status(status, list(self._window))
        row["rss_gb"] = self._rss_gb(status)
        if now - self._host_at >= 5.0:
            self._host_at = now
            with contextlib.suppress(httpx.HTTPError, ValueError, OSError):
                self._host = telemetry_fields(await self._get("/v1/yunshu/host"))
        if target != self.engine_url:
            return
        row.update(self._host)
        row["footprint_gb"] = memory_gib(status.get("memory") or {}, "footprint")
        watch = self.watch.update(
            now,
            self._pid,
            tuple(sorted(self._models.items())),
            # a load grows memory by design and the loaded set only changes when it ends: no baseline then
            None
            if any(
                isinstance(m, dict) and m.get("loading")
                for m in status.get("models") or []
            )
            else row["footprint_gb"],
            list(self._window),
            status.get("drafter_alarms"),
        )
        row["footprint_slope_gib_h"] = watch["slope_gib_h"]
        row["error_rate"] = watch["error_rate"]
        for alert in watch["raised"]:
            logger.warning("deployment alert: %s", alert)
            if self.store is not None:
                self.store.add_event(now, "deployment_alert", {"message": alert})
        if self.store is not None:
            self.store.add_sample(now, row)
            self.store.add_model_sample(now, model_rows_from_status(status))

    def _down(self, now: float, reason: str, status: int | None) -> None:
        self.errors += 1
        self.last_error, self.error_status = reason, status
        if self.up is not False:
            was_up = self.up
            self.up, self.since = False, now
            self.engine = {**self.engine}
            if self.store is not None:
                self.store.add_event(
                    now,
                    "engine_unreachable" if status is None else "engine_error",
                    {"reason": reason, "after_up": bool(was_up)},
                )
            logger.info(
                "engine %s: %s", "unreachable" if status is None else "error", reason
            )

    def _reachable(self, now: float, status: dict) -> None:
        uptime = finite_number(status.get("uptime_s"))
        pid = status.get("pid") if isinstance(status.get("pid"), int) else None
        restarted = (
            self._uptime is not None
            and uptime is not None
            and uptime + 2.0 < self._uptime
        ) or (self._pid is not None and pid is not None and pid != self._pid)
        if self.up is False and self.since is not None and self.store is not None:
            self.store.add_event(
                now, "engine_reachable", {"down_s": round(now - self.since, 1)}
            )
        if self.up is not True:
            self.since = now
        if restarted and self.store is not None:
            self.store.add_event(now, "engine_restarted", {"pid": pid})
        self.up, self.last_ok, self.last_error, self.error_status = (
            True,
            now,
            None,
            None,
        )
        if uptime is not None and (restarted or self.engine_started is None):
            self.engine_started = round(now - uptime, 1)
        self._uptime, self._pid = uptime, pid
        models = {
            str(m.get("id")): bool(m.get("loaded"))
            for m in status.get("models") or []
            if isinstance(m, dict) and m.get("id")
        }
        if self.store is not None:
            for mid, loaded in models.items():
                if loaded and not self._models.get(mid):
                    self.store.add_event(now, "model_loaded", {"model": mid})
            for mid, was in self._models.items():
                if was and not models.get(mid):
                    self.store.add_event(now, "model_unloaded", {"model": mid})
            err = status.get("load_error")
            err = err if isinstance(err, str) and err else None
            if err and err != self._load_error:
                self.store.add_event(now, "load_error", {"message": err[:240]})
            self._load_error = err
        else:
            self._load_error = status.get("load_error") or None
        self._models = models
        self.engine = {
            "version": status.get("version"),
            "state": status.get("state"),
            "uptime_s": uptime,
            "pid": pid,
            "load_error": self._load_error,
            "models": sorted(m for m, loaded in models.items() if loaded),
        }

    async def _take_requests(self, now: float) -> None:
        # A switch while a read is in flight: that page belongs to the previous engine, so drop it and leave
        # the new engine's cursor alone.
        target = self.engine_url
        try:
            page = await self._get(
                "/v1/yunshu/requests/recent",
                limit=512,
                **({"after_seq": self.seq} if self.seq is not None else {}),
            )
        except (httpx.HTTPError, ValueError, OSError):
            return
        if target != self.engine_url:
            return
        boot, latest = page.get("boot_id"), page.get("latest_seq")
        if self.boot_id is not None and boot != self.boot_id:
            # the engine restarted: the sequence started over; read everything that is in its ring
            self.boot_id, self.seq = boot, None
            try:
                page = await self._get("/v1/yunshu/requests/recent", limit=512)
            except (httpx.HTTPError, ValueError, OSError):
                return
            if target != self.engine_url:
                return
            latest = page.get("latest_seq")
        self.boot_id = boot
        missed = page.get("missed")
        if isinstance(missed, int) and missed > 0:
            self.requests_missed += missed
        for entry in reversed(page.get("data") or []):  # oldest first
            if self.store is not None:
                self.store.add_request(
                    {
                        **entry,
                        "engine_url": self.engine_url,
                        "engine_started": self.engine_started,
                    }
                )
            self.requests_recorded += 1
            if isinstance(entry.get("t"), (int, float)):
                self._window.append(entry)
        if isinstance(latest, int):
            self.seq = latest

    def _trim_window(self, now: float) -> None:
        while self._window and self._window[0].get("t", now) < now - 60:
            self._window.popleft()

    def _rss_gb(self, status: dict) -> float | None:
        """RSS of the engine process when it runs on this machine (psutil, one syscall)."""
        pid = status.get("pid")
        host = httpx.URL(self.engine_url).host
        if not isinstance(pid, int) or host not in LOCAL_HOSTS:
            return None
        try:
            import psutil

            return float(round(psutil.Process(pid).memory_info().rss / GIB, 3))
        except Exception:
            return None

    # ── loop ────────────────────────────────────────────────────────────
    async def run(self) -> None:
        while True:
            started = time.perf_counter()
            try:
                if self.pause is None or not self.pause.paused:
                    await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # a bug in one tick must not end the recorder
                self.errors += 1
                logger.exception("console poll failed")
            await asyncio.sleep(
                max(0.0, self.interval_s - (time.perf_counter() - started))
            )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _note_view(self, now: float, status: Any) -> None:
        """The engine shortens its status for a credential without the admin scope (no process id); then it also
        shows only that credential's requests, so say so instead of recording a part as the whole."""
        limited = isinstance(status, dict) and status.get("pid", 0) is None
        if limited and not self.limited:
            logger.warning(
                "the engine shows the console only its own requests: give it an admin credential "
                "(YUNSHU_CONSOLE_ENGINE_TOKEN) to record the history"
            )
            if self.store is not None:
                self.store.add_event(now, "history_limited")
        self.limited = limited

    def state(self) -> dict[str, Any]:
        return {
            "history_limited": self.limited,
            "watch": self.watch.state,
            "up": self.up,
            "since": self.since,
            "last_ok": self.last_ok,
            "last_error": self.last_error,
            "error_status": self.error_status,
            "engine_url": self.engine_url,
            "bind_host": self.bind_host,
            "engine_started": self.engine_started,
            "engine": self.engine,
            "poll_s": self.interval_s,
            "requests_recorded": self.requests_recorded,
            "requests_missed": self.requests_missed,
            "cursor": {"boot_id": self.boot_id, "seq": self.seq},
        }


class DeploymentWatch:
    """Bounded 30-minute footprint regression; restart/model changes reset the baseline.

    Alerts at >1 GiB/hour after 15 minutes, >=5% failed requests (>=20
    completions in 60 seconds), or a drafter the engine reports as failing. These are operational warnings, not leak verdicts:
    intentional cache growth is included. Persisted samples/events retain the history.
    """

    def __init__(self):
        self.samples = collections.deque(maxlen=7201)
        self.identity = None
        self.active = set()
        self.state = {"slope_gib_h": None, "error_rate": None, "alerts": []}

    def update(self, now, pid, models, footprint, requests, drafters=()):
        identity = (pid, models)
        if identity != self.identity:
            self.samples.clear()
            self.identity = identity
        if footprint is None or not math.isfinite(footprint):
            self.samples.clear()
        else:
            self.samples.append((now, footprint))
        while self.samples and self.samples[0][0] < now - 1800:
            self.samples.popleft()
        slope = None
        if len(self.samples) >= 15 and now - self.samples[0][0] >= 900:
            xs = [(t - now) / 3600 for t, _ in self.samples]
            ys = [v for _, v in self.samples]
            xm, ym = sum(xs) / len(xs), sum(ys) / len(ys)
            denominator = sum((x - xm) ** 2 for x in xs)
            if denominator:
                slope = (
                    sum((x - xm) * (y - ym) for x, y in zip(xs, ys, strict=True))
                    / denominator
                )
        completed = [
            r
            for r in requests
            if finite_number(r.get("status")) is not None and not r.get("cancelled")
        ]
        rate = (
            sum(r["status"] >= 400 for r in completed) / len(completed)
            if completed
            else None
        )
        alerts = set()
        if slope is not None and slope > 1.0:
            alerts.add("Footprint growth exceeds 1 GiB/h over the last 15–30 minutes")
        if rate is not None and len(completed) >= 20 and rate >= 0.05:
            alerts.add("Request error rate is at least 5% over the last minute")
        for d in drafters or ():
            alerts.add(
                f"Drafter for {d.get('model')} ({d.get('mode')}) is accepted far less than usual: "
                "decoding is slower than it was"
            )
        raised = sorted(alerts - self.active)
        self.active = alerts
        self.state = {
            "slope_gib_h": slope,
            "error_rate": rate,
            "alerts": sorted(alerts),
        }
        return {**self.state, "raised": raised}
