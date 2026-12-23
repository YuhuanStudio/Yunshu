"""What ``yunshu top`` reads from a running server and the numbers it derives from it.

Only fields the server already exposes are used; a field the server does not publish is ``None``
and the view prints ``-`` (never a guess). Sources, all read-only GETs:

    /v1/yunshu/status          models, requests in flight, 60 s throughput, GPU busy, version
    /v1/yunshu/memory          unified-memory owners, admission verdicts, idle release, storage tiers
    /v1/yunshu/requests/recent finished requests (cursor ``after_seq``): TTFT, status, speculative
    /v1/yunshu/history         engine tokens/s ring (seeds the sparkline)
    /v1/yunshu/spec-decode     lifetime speculative counters (needs the model-manager permission)
    /debug/spec-decode         the draft kind each loaded model runs (monitoring auth, YUNSHU_DEBUG_ROUTES=1)
    /v1/yunshu/host            thermal / power (CPU-only probes)
    /debug/kv-cache            APC lookup counters and per-model draft kind (monitoring auth)

The last three are optional: a 401 / 403 / 404 is remembered and the panel says so.
"""

from __future__ import annotations

import collections
import contextlib
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ._client import Gateway, GatewayError

SERIES_LEN = 240  # samples kept for the sparkline
RECENT_KEEP = 200  # finished requests kept client-side
TTFT_WINDOW_S = 60.0
ERROR_STATUS = 400


@dataclass
class Snapshot:
    """One poll: the raw answers plus what the feed kept between polls."""

    t: float
    status: dict[str, Any] | None = None
    memory: dict[str, Any] | None = None
    host: dict[str, Any] | None = None
    spec: dict[str, Any] | None = None
    debug_spec: dict[str, Any] | None = None
    kv: dict[str, Any] | None = None
    recent: list[dict[str, Any]] = field(default_factory=list)  # oldest first
    series: list[float] = field(
        default_factory=list
    )  # engine decode tok/s, oldest first
    unavailable: dict[str, str] = field(
        default_factory=dict
    )  # endpoint -> why it is empty
    error: str | None = None  # the status poll failed: everything else is stale


class Feed:
    """Polls the server and keeps what one answer cannot give: the finished-request cursor and the tok/s series."""

    _OPTIONAL = {
        "memory": "/v1/yunshu/memory",
        "host": "/v1/yunshu/host",
        "spec": "/v1/yunshu/spec-decode",
        "debug_spec": "/debug/spec-decode",
        "kv": "/debug/kv-cache",
    }

    def __init__(self, gw: Gateway, *, timeout: float = 5.0):
        self.gw = gw
        self.timeout = timeout
        self._recent: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=RECENT_KEEP
        )
        self._after_seq: int | None = None
        self._boot_id: str | None = None
        self._series: collections.deque[float] = collections.deque(maxlen=SERIES_LEN)
        self._gone: dict[str, str] = {}  # optional endpoints the server refused
        self._seeded = False
        self._pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="yunshu-top")

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _get(self, path: str) -> Any:
        return self.gw.get(path, timeout=self.timeout, internal=True)

    def poll(self) -> Snapshot:
        snap = Snapshot(t=time.time())
        recent_path = "/v1/yunshu/requests/recent?limit=100" + (
            f"&after_seq={self._after_seq}" if self._after_seq is not None else ""
        )
        futs = {
            "status": self._pool.submit(self._get, "/v1/yunshu/status"),
            "recent": self._pool.submit(self._get, recent_path),
        }
        for key, path in self._OPTIONAL.items():
            if key not in self._gone:
                futs[key] = self._pool.submit(self._get, path)
        if not self._seeded:
            futs["history"] = self._pool.submit(self._get, "/v1/yunshu/history?step=5")
        got: dict[str, Any] = {}
        for key, fut in futs.items():
            try:
                got[key] = fut.result()
            except GatewayError as exc:
                if key == "status":
                    snap.error = exc.detail or str(exc)
                elif key in self._OPTIONAL and exc.status in (401, 403, 404):
                    self._gone[key] = f"HTTP {exc.status}"
                else:
                    snap.unavailable[key] = exc.detail[:60] or "error"
        snap.unavailable.update(self._gone)
        if snap.error is not None:
            snap.recent = list(self._recent)
            snap.series = list(self._series)
            return snap
        snap.status = got.get("status")
        for key in self._OPTIONAL:
            setattr(snap, key, got.get(key))
        if self._take_recent(
            got.get("recent")
        ):  # the server restarted: read its whole ring now, not next poll
            with contextlib.suppress(GatewayError):
                self._take_recent(self._get("/v1/yunshu/requests/recent?limit=100"))
        if "history" in got:
            self._seed_series(got["history"])
        self._series.append(live_tps(snap.status))
        snap.recent = list(self._recent)
        snap.series = list(self._series)
        return snap

    def _take_recent(self, page: Any) -> bool:
        """Append a page of finished requests; True when ``boot_id`` changed (the page is then dropped and the cursor reset)."""
        if not isinstance(page, dict):
            return False
        boot = page.get("boot_id")
        restarted = self._boot_id is not None and boot != self._boot_id
        self._boot_id = boot
        if restarted:
            self._recent.clear()
            self._after_seq = None
            return True
        rows = list(page.get("data") or [])
        rows.reverse()  # the server answers newest first
        self._recent.extend(rows)
        latest = page.get("latest_seq")
        if isinstance(latest, int):
            self._after_seq = latest
        return False

    def _seed_series(self, history: Any) -> None:
        self._seeded = True
        series = (history or {}).get("series") or {}
        for v in series.get("completion_tokens_per_s") or []:
            self._series.append(float(v) if isinstance(v, (int, float)) else 0.0)


def live_tps(status: dict[str, Any] | None) -> float:
    return float(((status or {}).get("throughput") or {}).get("live_decode_tps") or 0.0)


# -- derived views -----------------------------------------------------------


def request_rows(status: dict[str, Any] | None) -> list[dict[str, Any]]:
    """In-flight requests, one flat row each. ``client`` is None: the server does not publish who sent a request."""
    items = ((status or {}).get("requests") or {}).get("items") or []
    rows = []
    for r in items:
        off = r.get("offsets_ms") or {}
        phase = str(r.get("phase") or "?")
        pct = r.get("percent")
        if phase == "queued":
            stage = f"queued #{r.get('queue_position', 0) + 1}"
        elif phase == "prefill":
            stage = (
                f"prefill {pct:.0f}%" if isinstance(pct, (int, float)) else "prefill"
            )
        else:
            stage = phase
        rows.append(
            {
                "id": str(r.get("request_id") or "?"),
                "model": r.get("model"),
                "phase": phase,
                "stage": stage,
                "path": r.get("path"),
                "stream": r.get("stream"),
                "client": r.get("client"),
                "prompt": r.get("prompt_tokens"),
                "cached": r.get("cached_tokens"),
                "gen": r.get("completion_tokens"),
                "tps": r.get("tokens_per_second") if phase == "decode" else None,
                "ttft_ms": off.get("first_token"),
                "age_s": r.get("elapsed_s"),
                "raw": r,
            }
        )
    return rows


SORTS: dict[str, str] = {
    "age": "age_s",
    "tok/s": "tps",
    "prompt": "prompt",
    "gen": "gen",
    "ttft": "ttft_ms",
    "model": "model",
    "stage": "phase",
}


def sort_rows(
    rows: list[dict[str, Any]], key: str, reverse: bool
) -> list[dict[str, Any]]:
    field_name = SORTS.get(key, "age_s")

    # a missing value sorts last whichever way the order runs
    present = [r for r in rows if r.get(field_name) is not None]
    absent = [r for r in rows if r.get(field_name) is None]
    present.sort(key=lambda r: r[field_name], reverse=reverse)
    return present + absent


def filter_rows(rows: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    needle = text.strip().lower()
    if not needle:
        return rows
    return [
        r
        for r in rows
        if needle
        in " ".join(
            str(r.get(f) or "") for f in ("id", "model", "phase", "stage", "path")
        ).lower()
    ]


def model_rows(snap: Snapshot) -> list[dict[str, Any]]:
    """Loaded and registered models with what the server says about each (drafter kind needs /debug or /spec-decode)."""
    status = snap.status or {}
    draft: dict[str, str | None] = {}
    for m in (snap.debug_spec or {}).get("models") or []:
        draft[m.get("model_id")] = m.get("draft_kind")
    busy = status.get("gpu") or {}
    owners = (snap.memory or {}).get("owners") or []
    weights = {o["id"]: o.get("bytes") for o in owners if o.get("kind") == "weights"}
    drafter = {
        o["id"]: o.get("bytes") for o in owners if o.get("kind") == "drafter_weights"
    }
    rows = []
    for m in status.get("models") or []:
        mid = m.get("id")
        if m.get("loading"):
            state = "loading"
        elif m.get("error"):
            state = "error"
        elif m.get("loaded"):
            state = "loaded"
        else:
            state = "idle"
        gpu = busy.get(mid) or {}
        rows.append(
            {
                "id": mid,
                "kind": m.get("kind"),
                "state": state,
                "pinned": bool(m.get("pinned")),
                "weights_bytes": weights.get(mid)
                or m.get("size_bytes")
                or (int(m["size_gb"] * 2**30) if m.get("size_gb") else None),
                "drafter_bytes": drafter.get(mid),
                # /debug/spec-decode reports draft_kind "mtp" for every Engine (the runner default), so it only counts
                # when the ledger measured drafter weights for the model
                "drafter": draft.get(mid) if drafter.get(mid) else None,
                "idle_s": m.get("idle_s"),
                "expires_in_s": m.get("expires_in_s"),
                "gpu_idle_fraction": _first(gpu, ("round_driver", "idle_fraction"))
                or _first(gpu, ("slices", "idle_fraction")),
                "error": m.get("error"),
            }
        )
    return rows


def _first(d: dict[str, Any], path: tuple[str, ...]) -> Any:
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)  # type: ignore[assignment]
    return d


def finished_in_window(
    recent: list[dict[str, Any]], now: float, window_s: float = TTFT_WINDOW_S
) -> list[dict[str, Any]]:
    return [r for r in recent if now - float(r.get("t") or 0.0) <= window_s]


def ttft_percentiles(
    recent: list[dict[str, Any]], now: float
) -> tuple[float | None, float | None]:
    vals = sorted(
        float(r["ttft_ms"])
        for r in finished_in_window(recent, now)
        if r.get("ttft_ms") is not None
    )
    if not vals:
        return None, None
    p50 = statistics.median(vals)
    p95 = vals[min(len(vals) - 1, int(round(0.95 * (len(vals) - 1))))]
    return p50, p95


def apc_hit(snap: Snapshot) -> dict[str, Any]:
    """APC hit rate: lookup counters when /debug/kv-cache answered, else the token share of recent prompts served from cache."""
    hits = misses = 0
    for c in (snap.kv or {}).get("caches") or []:
        a = c.get("apc") or {}
        hits += int(a.get("lookups_hit") or 0)
        misses += int(a.get("lookups_miss") or 0)
    out: dict[str, Any] = {
        "lookup_rate": None,
        "token_rate": None,
        "lookups": hits + misses,
    }
    if hits + misses:
        out["lookup_rate"] = hits / (hits + misses)
    window = finished_in_window(snap.recent, snap.t, 300.0)
    prompt = sum(int(r.get("prompt_tokens") or 0) for r in window)
    if prompt:
        out["token_rate"] = (
            sum(int(r.get("cached_tokens") or 0) for r in window) / prompt
        )
    return out


def spec_summary(snap: Snapshot) -> list[dict[str, Any]]:
    """Per speculative mode: rounds, accepted tokens per round, acceptance. Lifetime counters (/spec-decode)
    when readable, else the mean of finished requests' own ``speculative`` blocks."""
    out = []
    for m in (snap.spec or {}).get("data") or []:
        rounds, drafted, acc = (
            int(m.get("num_drafts") or 0),
            int(m.get("num_draft_tokens") or 0),
            int(m.get("num_accepted_tokens") or 0),
        )
        out.append(
            {
                "mode": m.get("mode"),
                "rounds": rounds,
                "per_round": acc / rounds if rounds else None,
                "acceptance": acc / drafted if drafted else None,
                "source": "lifetime",
            }
        )
    if out:
        return out
    accs = [
        (r["speculative"].get("mode"), r["speculative"].get("acceptance_rate"))
        for r in finished_in_window(snap.recent, snap.t, 300.0)
        if isinstance(r.get("speculative"), dict)
        and r["speculative"].get("acceptance_rate") is not None
    ]
    modes = {m for m, _ in accs}
    for mode in sorted(modes, key=str):
        vals = [a for m, a in accs if m == mode]
        out.append(
            {
                "mode": mode,
                "rounds": None,
                "per_round": None,
                "acceptance": sum(vals) / len(vals),
                "source": "recent",
            }
        )
    return out


def errors(recent: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Finished requests that failed or were cut: HTTP status >= 400, cancelled, or a length / error finish."""
    out = []
    for r in recent:
        st = r.get("status")
        bad = (isinstance(st, int) and st >= ERROR_STATUS) or r.get("cancelled")
        if bad or r.get("finish_reason") in ("error", "timeout"):
            out.append(r)
    return out


def owner_bytes(memory: dict[str, Any] | None, kind: str) -> int | None:
    vals = [
        o.get("bytes")
        for o in (memory or {}).get("owners") or []
        if o.get("kind") == kind
    ]
    vals = [v for v in vals if v is not None]
    return sum(vals) if vals else None


def to_json(snap: Snapshot, now: float | None = None) -> dict[str, Any]:
    """The snapshot as ``yunshu top --json`` prints it: the raw answers plus the derived rows."""
    now = snap.t if now is None else now
    p50, p95 = ttft_percentiles(snap.recent, now)
    return {
        "object": "yunshu.top",
        "t": snap.t,
        "error": snap.error,
        "unavailable": snap.unavailable,
        "status": snap.status,
        "memory": snap.memory,
        "host": snap.host,
        "models": model_rows(snap),
        "requests": [
            {k: v for k, v in r.items() if k != "raw"}
            for r in request_rows(snap.status)
        ],
        "throughput_series": snap.series,
        "ttft_ms": {"p50": p50, "p95": p95, "window_s": TTFT_WINDOW_S},
        "apc": apc_hit(snap),
        "speculative": spec_summary(snap),
        "errors": errors(snap.recent)[-20:],
    }
