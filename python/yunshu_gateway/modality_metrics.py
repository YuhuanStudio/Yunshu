"""Per-model activity of every modality: what the console shows for each loaded model.

Text and vision requests are recorded by ``x_yunshu`` (TTFT, prefill / decode speed). The other modalities
(embeddings, speech, transcription, images, reranking, OCR) are timed here: the middleware opens a :class:`Call`
for every request to one of :data:`MODALITY_PATHS`, the route fills in what it measured (items, characters, seconds
of audio, denoising steps) with :func:`note`, and a finished call becomes a row of the finished-request ring like a
text request does. Every finished row, whatever its modality, feeds :func:`observe`, which keeps a bounded window
and cumulative totals per model; :func:`activity` turns them into the rates of the model's own unit.

A rate is ``None`` when the window holds nothing to divide, never 0 and never a guess.
"""

from __future__ import annotations

import collections
import contextvars
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from yunshu_engine.serving.work_scheduler import WorkClass

# Path -> modality, for the POST endpoints that run a non-text model.
MODALITY_PATHS: dict[str, str] = {
    "/v1/embeddings": "embedding",
    "/v1/pooling": "embedding",
    "/pooling": "embedding",
    "/v1/audio/speech": "tts",
    "/v1/audio/speech/stream": "tts",
    "/v1/audio/transcriptions": "asr",
    "/v1/audio/translations": "asr",
    "/v1/images/generations": "image",
    "/v1/images/generations/stream": "image",
    "/v1/images/edits": "image",
    "/v1/images/variations": "image",
    "/v1/rerank": "rerank",
    "/v1/score": "rerank",
    "/v1/classify": "rerank",
    "/v1/ocr": "ocr",
}

# the unprefixed aliases
MODALITY_PATHS.update({p[3:]: m for p, m in list(MODALITY_PATHS.items())})

# The counters a route may note (all additive, all numbers).
COUNTERS = ("items", "tokens", "chars", "audio_s", "steps", "images", "docs", "pages")

_KEEP_S = 600.0  # rows older than this leave the per-model window
_KEEP_ROWS = 2048


@dataclass
class Call:
    """One in-flight non-text request."""

    request_id: str
    modality: str
    path: str
    arrived: float = field(default_factory=time.perf_counter)
    arrived_wall: float = field(default_factory=time.time)
    model: str | None = None
    work: WorkClass = field(default_factory=WorkClass)
    counters: dict[str, float] = field(default_factory=dict)
    # the request's ASGI state: the auth layer writes ``actor`` into it after this record exists
    scope_state: dict[str, Any] = field(default_factory=dict, repr=False)
    # seconds the request's closures ran on the MLX thread (engine_clock)
    engine_s: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def actor(self) -> str | None:
        return self.scope_state.get("actor")

    def add_engine_s(self, seconds: float) -> None:
        with self._lock:
            self.engine_s += seconds


current_call: contextvars.ContextVar[Call | None] = contextvars.ContextVar(
    "yunshu_modality_call", default=None
)


def note(model: str | None = None, **counters: float | None) -> None:
    """Record what the running route measured: the model that answered and any of :data:`COUNTERS`.

    A no-op outside a tracked modality request. Counters add up when a route notes them in pieces."""
    call = current_call.get()
    if call is None:
        return
    if model:
        call.model = model
    for key, value in counters.items():
        if key in COUNTERS and isinstance(value, (int, float)) and value >= 0:
            call.counters[key] = call.counters.get(key, 0.0) + float(value)


class _Ledger:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[str, Call] = {}
        self._rows: dict[str, collections.deque[dict[str, Any]]] = {}
        self._totals: dict[str, dict[str, float]] = {}

    def begin(self, call: Call) -> None:
        with self._lock:
            self._active[call.request_id + ":" + str(id(call))] = call

    def end(self, call: Call) -> None:
        with self._lock:
            self._active.pop(call.request_id + ":" + str(id(call)), None)

    def active_calls(self) -> list[Call]:
        with self._lock:
            return sorted(self._active.values(), key=lambda c: c.arrived)

    def get(self, request_id: str) -> Call | None:
        return next(
            (c for c in self.active_calls() if c.request_id == request_id), None
        )

    def observe(self, entry: dict[str, Any]) -> None:
        model = entry.get("model")
        if not isinstance(model, str) or not model:
            return
        row: dict[str, Any] = {
            "t": float(entry.get("t") or time.time()),
            "modality": entry.get("modality") or "text",
            "duration_s": entry.get("duration_s"),
            "engine_s": entry.get("engine_s"),
            "prompt_tokens": entry.get("prompt_tokens") or 0,
            "completion_tokens": entry.get("completion_tokens") or 0,
            "cached_tokens": entry.get("cached_tokens") or 0,
            "prefill_tokens": entry.get("prefill_tokens"),
            "prefill_ms": entry.get("prefill_ms"),
            "prefill_tps": entry.get("prefill_tps"),
            "decode_tokens": entry.get("decode_tokens"),
            "decode_ms": entry.get("decode_ms"),
            "decode_tps": entry.get("decode_tps"),
            "ttft_ms": entry.get("ttft_ms"),
            **{k: entry.get(k) or 0 for k in COUNTERS},
        }
        with self._lock:
            rows = self._rows.setdefault(model, collections.deque(maxlen=_KEEP_ROWS))
            rows.append(row)
            cutoff = row["t"] - _KEEP_S
            while rows and rows[0]["t"] < cutoff:
                rows.popleft()
            tot = self._totals.setdefault(model, {"requests": 0.0})
            tot["requests"] += 1
            for k in COUNTERS:
                tot[k] = tot.get(k, 0.0) + float(row[k])
            tot["prompt_tokens"] = tot.get("prompt_tokens", 0.0) + row["prompt_tokens"]
            tot["completion_tokens"] = (
                tot.get("completion_tokens", 0.0) + row["completion_tokens"]
            )

    def window(self, model: str, window_s: float, now: float) -> list[dict[str, Any]]:
        with self._lock:
            rows = list(self._rows.get(model) or ())
        return [r for r in rows if r["t"] >= now - window_s]

    def totals(self, model: str) -> dict[str, float]:
        with self._lock:
            return dict(self._totals.get(model) or {})

    def clear(self) -> None:
        with self._lock:
            self._active.clear()
            self._rows.clear()
            self._totals.clear()


ledger = _Ledger()


def observe(entry: dict[str, Any]) -> None:
    """Feed one finished request (any modality) into the per-model window."""
    ledger.observe(entry)


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def _per_second(num: float, den: float, digits: int = 2) -> float | None:
    return round(num / den, digits) if den > 0 and num > 0 else None


class ColdPrefill:
    """Which finished requests count as a real prefill. A turn whose prompt is mostly cached prefills a few hundred
    tokens, and its prefill phase (first-token time minus prefill start) is dominated by the prefix-cache restore and
    scheduling, so its tokens / seconds is a restore cost, not a prefill speed (27B showed ~280 tok/s beside a real
    ~900 tok/s). A row counts when it prefilled at least ``MIN_FRESH`` tokens and at least as many as it restored."""

    MIN_FRESH = 512

    @classmethod
    def counts(cls, fresh: float, cached: float) -> bool:
        return fresh >= cls.MIN_FRESH and fresh >= cached


def _weighted(
    rows: list[dict[str, Any]], tokens: str, ms: str, keep=None
) -> float | None:
    """Sum of tokens over sum of seconds across ``rows`` that carry both; a rate over rows is never a mean of rates."""
    n = s = 0.0
    for r in rows:
        t, m = r.get(tokens), r.get(ms)
        if (
            not isinstance(t, (int, float))
            or not isinstance(m, (int, float))
            or t <= 0
            or m <= 0
        ):
            continue
        if keep is not None and not keep(r):
            continue
        n += t
        s += m / 1000.0
    return round(n / s, 1) if s > 0 else None


def cold_prefill_tps(rows: list[dict[str, Any]]) -> float | None:
    """Token-weighted prefill speed over the rows that had a real prefill (:class:`ColdPrefill`)."""
    return _weighted(
        rows,
        "prefill_tokens",
        "prefill_ms",
        lambda r: ColdPrefill.counts(r["prefill_tokens"], r.get("cached_tokens") or 0),
    )


def decode_tps(rows: list[dict[str, Any]]) -> float | None:
    """Token-weighted decode speed: decoded tokens over decode seconds, summed across the rows."""
    return _weighted(rows, "decode_tokens", "decode_ms")


def _busy_s(rows: list[dict[str, Any]]) -> float:
    """Seconds the model worked on ``rows``: the time its closures ran on the MLX thread when every row has it
    (``rates_basis`` "engine"), else the requests' wall time, which includes waiting behind other models."""
    return sum(float(r.get("engine_s") or r.get("duration_s") or 0) for r in rows)


def rates_basis(modality: str, rows: list[dict[str, Any]]) -> str:
    """ "engine" for text (phase timestamps) and for a family whose every row carries engine-measured time."""
    if modality in ("text", "vision", "llm", "vlm", "omni"):
        return "engine"
    return (
        "engine"
        if rows and all(r.get("engine_s") for r in rows)
        else "request_wall_time"
    )


def rates(modality: str, rows: list[dict[str, Any]], window_s: float) -> dict[str, Any]:
    """The rates of a model's own unit over ``rows`` (the finished requests of the window)."""
    busy = _busy_s(rows)

    def total(key: str) -> float:
        return sum(float(r.get(key) or 0) for r in rows)

    if modality in ("text", "vision", "llm", "vlm", "omni"):
        ttft = [float(r["ttft_ms"]) for r in rows if r.get("ttft_ms")]
        return {
            "decode_tps": decode_tps(rows),
            "prefill_tps": cold_prefill_tps(rows),
            "ttft_p50_ms": round(p, 1)
            if (p := _percentile(ttft, 0.5)) is not None
            else None,
            "completion_tokens_per_s": _per_second(
                total("completion_tokens"), window_s
            ),
            "prompt_tokens_per_s": _per_second(total("prompt_tokens"), window_s),
        }
    if modality == "embedding":
        return {
            "items_per_s": _per_second(total("items"), busy),
            "tokens_per_s": _per_second(total("tokens"), busy, 1),
        }
    if modality == "asr":
        return {
            "realtime_factor": _per_second(total("audio_s"), busy),
            "audio_s": round(total("audio_s"), 1) or None,
        }
    if modality == "tts":
        return {
            "chars_per_s": _per_second(total("chars"), busy, 1),
            "realtime_factor": _per_second(total("audio_s"), busy),
            "audio_s": round(total("audio_s"), 1) or None,
        }
    if modality == "image":
        images = total("images")
        return {
            "steps_per_s": _per_second(total("steps"), busy),
            "s_per_image": round(busy / images, 2) if images and busy else None,
            "images": int(images) or None,
        }
    if modality == "rerank":
        return {"docs_per_s": _per_second(total("docs"), busy, 1)}
    if modality == "ocr":
        return {"pages_per_s": _per_second(total("pages"), busy)}
    return {}


def activity(
    model_id: str,
    modality: str,
    active: int = 0,
    window_s: float = 60.0,
    now: float | None = None,
) -> dict[str, Any]:
    """What one model did: in-flight count, the window's request count and rates of its own unit, and totals.

    ``modality`` is the family of the model's kind. A model can answer other families too (a text checkpoint that
    serves embeddings), so ``by_modality`` carries the window of every family it actually served."""
    now = time.time() if now is None else now
    rows = ledger.window(model_id, window_s, now)
    totals = ledger.totals(model_id)
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r["modality"], []).append(r)
    by_modality = {
        m: {
            "requests": len(g),
            "last_t": g[-1]["t"],
            "rates": rates(m, g, window_s),
        }
        for m, g in groups.items()
    }
    return {
        "modality": modality,
        "active": active,
        "window_s": window_s,
        "requests": len(rows),
        "total_requests": int(totals.get("requests", 0)),
        "last_t": rows[-1]["t"] if rows else None,
        "rates": rates(modality, groups.get(modality, []), window_s),
        # Text speeds come from the engine's own phase timestamps and the other families from the time the request's
        # closures ran on the MLX thread; a row without that falls back to the request's wall time (which includes
        # waiting for the GPU behind other models) and the basis says so.
        "rates_basis": rates_basis(modality, groups.get(modality, [])),
        "by_modality": by_modality,
        "totals": {k: totals[k] for k in COUNTERS if totals.get(k)},
    }


KIND_MODALITY = {
    "llm": "text",
    "vlm": "text",
    "omni": "text",
    "image_gen": "image",
    "video": "image",
    "embedding": "embedding",
    "classifier": "rerank",
    "reranker": "rerank",
}


def modality_of_kind(kind: str | None) -> str:
    """The metric family of a model kind (tts, asr, ocr keep their own name)."""
    return KIND_MODALITY.get(kind or "llm", kind or "text")


def finished_entry(
    call: Call, status: int, served: str | None
) -> dict[str, Any] | None:
    """The finished-request ring row of a successful call; None when no model answered."""
    model = served or call.model
    if status != 200 or not model:
        return None
    duration = time.perf_counter() - call.arrived
    c = call.counters
    entry: dict[str, Any] = {
        "t": time.time(),
        "request_id": call.request_id,
        "model": model,
        "model_alias": call.model,
        "modality": call.modality,
        "path": call.path,
        "status": status,
        "stream": False,
        "duration_s": round(duration, 4),
        "prompt_tokens": int(c.get("tokens", 0)),
        "completion_tokens": 0,
        "cached_tokens": 0,
        "prefill_tps": None,
        "decode_tps": None,
        "ttft_ms": None,
        "t0_wall": call.arrived_wall,
        "engine_s": round(call.engine_s, 4) if call.engine_s > 0 else None,
        "offsets_ms": {"done": round(duration * 1000, 1)},
        "cancelled": False,
    }
    for key in COUNTERS:
        if key in c:
            entry[key] = round(c[key], 4)
    return entry


def wav_seconds(data: bytes | None) -> float | None:
    """Duration of RIFF/WAV bytes from the header (frames / rate); None for anything else."""
    if not data or data[:4] != b"RIFF":
        return None
    import io
    import wave

    try:
        with wave.open(io.BytesIO(data)) as w:
            return w.getnframes() / w.getframerate() if w.getframerate() else None
    except (wave.Error, EOFError):
        return None
