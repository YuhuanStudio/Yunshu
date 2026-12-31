"""Yunshu API extensions: request ids, queue visibility, prefill progress, per-response stats.

Everything here is additive and namespaced, so the OpenAI / Anthropic / Ollama SDKs keep
working unchanged:

- ``X-Request-Id`` is accepted (or generated) for every request and echoed on every response,
  errors included; the same id cancels the generation (``DELETE /v1/requests/{id}``).
- streaming responses get ``: yunshu-progress {...}`` SSE *comment* lines while the request
  waits or prefills (comments are ignored by every SSE parser), and a final ``x_yunshu`` object
  in the usage chunk (plus a ``: yunshu-stats`` comment when the client did not ask for usage).
- non-streaming JSON responses get a top-level ``x_yunshu`` object and ``X-Yunshu-*`` headers.
- ``X-Yunshu-Queue-Position`` / ``X-Yunshu-Queue-Est-Wait-Ms`` say how busy the server was when
  the request arrived.
- a full server (``YUNSHU_QUEUE_LIMIT``) or one short of memory refuses new generation requests
  with a retryable 429 / 503 (``admission.py``) instead of queueing them without bound.
- ``X-Yunshu-Deadline-Ms: N`` is a per-request wall-clock deadline from arrival, queue wait
  included: past it the generation is cancelled and the client gets a 504 (or, once a stream has
  started, one terminal error event), never a hang.
- ``X-Yunshu-Class: background`` marks a request that yields to interactive ones (``request_class.py``);
  ``x_yunshu.class`` says which class a request ran as.
- ``X-Yunshu-Cache-Store: off`` lets a one-shot request (summary, title, classifier) reuse any
  cached prefix but keep its own prompt out of the APC / prefix cache (omlx c4bb311e).
- ``x_yunshu.cancelled`` (``X-Yunshu-Cancelled: true``) marks an answer cut short by a cancel
  request or a deadline, so a truncated answer is not mistaken for a finished one.
- ``x_yunshu.budget`` says when ``max_tokens`` (and ``thinking_budget``) were clamped to the room
  the prompt leaves in the context window.
- ``x_yunshu.context_policy`` / ``X-Yunshu-Context-Policy`` report what the context-window
  manager removed from the prompt, when it did.
- ``x_yunshu.sampling`` gives the temperature / top_p / top_k the request ran with and where each
  came from: ``request``, the model's ``generation_config`` or the ``api_default``.

The measurements come from the engine's live ``RunStats`` (the batch runner) when the
request reaches it, and from the gateway's own clock otherwise, so the fields are best-effort
and ``null`` when unknown.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from yunshu_engine import settings
from yunshu_engine.engine_clock import busy_sink
from yunshu_engine.request_tracker import current_request_id, current_request_info
from yunshu_engine.serving.work_scheduler import (
    POLICY,
    PRESENCE,
    WorkClass,
    current_class,
)

from . import modality_metrics
from .draft_watch import watch as draft_watch
from .middleware.disconnect import SCOPE_KEY as DISCONNECT_KEY
from .net.loopback import is_internal_probe

if TYPE_CHECKING:
    from .registry import EngineRegistry

_log = logging.getLogger("yunshu.gateway.response")

REQUEST_ID_HEADER = "X-Request-Id"
# How long a stream past its deadline waits for the engine to wind down before the response
# is ended anyway.
_DEADLINE_GRACE_S = 10.0
_ID_OK = re.compile(r"^[A-Za-z0-9._:\-]{1,128}$")

# Generation endpoints whose requests are tracked (queue position, progress, cancel by id).
TRACKED_PATHS = frozenset(
    {
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/completions",
        "/completions",
        "/v1/responses",
        "/v1/messages",
        "/messages",
    }
)
# Endpoints whose JSON / SSE bodies get the ``x_yunshu`` object.
STATS_PATHS = frozenset(
    {
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/completions",
        "/completions",
        "/v1/messages",
        "/messages",
        "/v1/responses",
    }
)
_RESPONSES_TERMINAL = frozenset(
    {"response.completed", "response.incomplete", "response.failed"}
)
_RESPONSES_DELTAS = frozenset(
    {
        "response.output_text.delta",
        "response.reasoning_text.delta",
        "response.reasoning_summary_text.delta",
        "response.function_call_arguments.delta",
        "response.refusal.delta",
    }
)


def _spec_reason(st: Any) -> str | None:
    """``reasons.spec`` from what the request did (``spec_metrics.spec_reason``); None without stats."""
    if st is None:
        return None
    from yunshu_engine.spec_metrics import spec_reason

    return spec_reason(st)


def dialect(path: str) -> str:
    """Which wire format a tracked path speaks: chat (OpenAI chat / completions),
    anthropic (Messages) or responses (OpenAI Responses)."""
    if path.endswith("/messages"):
        return "anthropic"
    if path.endswith("/responses"):
        return "responses"
    return "chat"


def normalize_usage(usage: dict | None) -> dict:
    """Any dialect's usage object as chat-style ``prompt_tokens`` / ``completion_tokens`` /
    ``prompt_tokens_details.cached_tokens`` (what build_stats reads); ``{}`` when empty."""
    if not isinstance(usage, dict):
        return {}
    out: dict[str, Any] = {}
    prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
    completion = usage.get("completion_tokens", usage.get("output_tokens"))
    if prompt is not None:
        out["prompt_tokens"] = prompt
    if completion is not None:
        out["completion_tokens"] = completion
    cached = (
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or (usage.get("input_tokens_details") or {}).get("cached_tokens")
        or usage.get("cache_read_input_tokens")
    )
    if cached:
        out["prompt_tokens_details"] = {"cached_tokens": cached}
    return out


CACHE_STORE_HEADER = "X-Yunshu-Cache-Store"


def cache_store_off(raw: str | bytes | None) -> bool:
    """True for ``X-Yunshu-Cache-Store: off`` (case/space-insensitive); any other value, or
    none, keeps the default of storing."""
    if isinstance(raw, bytes):
        raw = raw.decode("latin-1")
    return isinstance(raw, str) and raw.strip().lower() == "off"


def sanitize_request_id(raw: str | bytes | None) -> str | None:
    """A client-supplied request id when it is short and header-safe, else None."""
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("latin-1", "replace")
    raw = raw.strip()
    return raw if _ID_OK.match(raw) else None


def served_model(registry: EngineRegistry | None, requested: str | None) -> str | None:
    """The model that actually answers: in single-model mode every requested name maps to the one
    served model, so a client's alias ("m", "local") is not what the console should show."""
    try:
        if registry is not None and registry.model_manager is None:
            return (
                registry.display_model_id
                or getattr(registry.get_engine(), "model_name", None)
                or requested
            )
    except Exception:  # noqa: BLE001 - display only
        pass
    return requested


def new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:24]}"


@dataclass
class RequestInfo:
    """Per-HTTP-request live record (one per tracked generation request)."""

    request_id: str
    method: str
    path: str
    arrived: float = field(default_factory=time.perf_counter)
    arrived_wall: float = field(default_factory=time.time)
    latency_marks: dict[str, float] = field(default_factory=dict)
    model: str | None = None
    structured_output: dict | None = None
    gen: Any = None  # ActiveGeneration, linked by RequestTracker.register()
    # the generations before ``gen`` in the same reply: the rounds of a tool loop, or the other choices
    earlier: list = field(default_factory=list, repr=False)
    # the record of a generation of the server's own that runs inside this request (a compaction's summary)
    hidden: RequestInfo | None = field(default=None, repr=False)
    engine_request_id: str | None = None
    stream: bool = False
    status: int = 0
    internal: bool = False  # our own probe (``loopback.is_internal_probe``)
    # the family of the sending program (serve_log.client_family)
    client: str | None = None
    t_first_chunk: float | None = None  # first content event seen on the wire
    t_done: float | None = None
    stats_sent: bool = False  # the stream carried the x_yunshu stats already
    usage: dict | None = None
    queue_position: int = 0
    queue_est_wait_ms: float = 0.0
    cancel_requested: bool = False
    abandoned: bool = False  # the client went away before the reply was complete
    deadline_ms: int | None = None
    deadline_exceeded: bool = False
    # False when the client sent ``X-Yunshu-Cache-Store: off``: lookups still run, nothing is stored.
    cache_store: bool = True
    # What a context policy removed from the prompt (set through ``context_budget.publish_report``);
    # None when nothing was.
    context_policy: dict | None = None
    # Generations in flight (this one included) when it was admitted; serve log only.
    work: WorkClass = field(default_factory=WorkClass)
    # a client's subagent sent it: admitted after other waiting interactive requests (``Policy.admission_order``)
    subagent: bool = False
    concurrency_start: int = 0
    # The token budget when the prompt left less room than max_tokens asked for
    # (``token_budget.TokenBudget.report``); None when the request fit.
    budget: dict | None = None
    # The sampling values the request ran with and where each came from (request /
    # generation_config / api_default); set by ``sampling_defaults.resolve_sampling``.
    sampling: dict | None = None
    # Request fields the route parses but does not act on (see ``note_ignored``); reported, never silent.
    ignored_fields: list[str] | None = None
    # Tool-call parse outcome of the response(s): calls parsed, and tool-call markup blocks that
    # yielded no call (counts only; set by yunshu_engine.tool_format.record_tool_outcome).
    tool_calls_parsed: int | None = None
    tool_markup_failed: int | None = None
    # the reply ended with calls the client has to run (``_note_finish``); tools the server ran itself do not count
    client_runs_tools: bool = False
    # why a call the model wrote did not reach the client (x_yunshu.tool_calls_not_delivered)
    tool_calls_not_delivered: list[str] | None = None
    # how the gateway ended the reply (OutputState.ending); None for a route without the pipeline
    ending: str | None = None
    # milliseconds this request waited for its model to load; None when it was already loaded
    load_ms: float | None = None
    # The engines of the app serving it (None for a record built outside the middleware).
    registry: EngineRegistry | None = field(default=None, repr=False)
    api_key_id: str | None = None  # the stored API key that made the request, if any
    # Tokens of the key's daily quota held for this request (its max_tokens) until it ends; see reserve_quota.
    quota_reserved: int = 0
    # The request's ASGI state dict: the auth layer stamps ``actor`` into it after this record exists.
    scope_state: dict | None = field(default=None, repr=False)
    _rate: tuple[float, int, float] | None = None  # (t, processed, ema tokens/s)
    _gen_samples: list = field(default_factory=list)  # (t, generated) while decoding

    def stop(self) -> None:
        """Stop the generation wherever it is: queued (applied when it registers), running, or the summary of a
        compaction that runs before it."""
        for info in (self, self.hidden):
            if info is None:
                continue
            info.cancel_requested = True
            if info.gen is not None:
                info.gen.cancelled = True
                info.gen.cancel_event.set()

    @property
    def stats(self):
        return self.gen.stats if self.gen is not None else None

    @property
    def rounds(self) -> list:
        """The engine's record of every generation of this reply that produced a token, the first one first."""
        found: list = []
        for gen in (*self.earlier, self.gen):
            st = gen.stats if gen is not None else None
            if (
                st is not None
                and getattr(st, "t_first", None)
                and not any(st is had for had in found)
            ):
                found.append(st)
        return sorted(found, key=lambda st: st.t_first)

    @property
    def actor(self) -> str | None:
        """Who made the request (``owner`` or ``key:<id>``); None until the auth layer has run."""
        return (self.scope_state or {}).get("actor")


# Identifies this process: a reader that follows the finished-request ring by sequence number
# (the console process) starts over when it changes, so a restart never makes it skip or repeat.
BOOT_ID = uuid.uuid4().hex[:12]


class _Registry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        # keyed by the record itself: a client may repeat an X-Request-Id while the first attempt still runs
        self._active: dict[int, RequestInfo] = {}
        self._recent: collections.deque[dict] = collections.deque(maxlen=512)
        self._dropped = 0  # finished rows pushed out of the full ring (oldest first)
        self._listeners: list[Callable[[], None]] = []

    def add_listener(self, fn: Callable[[], None]) -> None:
        """``fn()`` runs (on the calling thread, after the lock is released) whenever a request
        arrives, leaves or is recorded: the console change feed wakes its samplers with it."""
        self._listeners.append(fn)

    def _notify(self) -> None:
        for fn in list(self._listeners):
            with contextlib.suppress(
                Exception
            ):  # a listener must never break a request
                fn()

    def add(self, info: RequestInfo) -> None:
        with self._lock:
            self._active[id(info)] = info
        self._notify()

    def remove(self, info: RequestInfo) -> None:
        with self._lock:
            self._active.pop(id(info), None)
        self._notify()

    def get(self, request_id: str) -> RequestInfo | None:
        with self._lock:
            live = list(self._active.values())
        for i in reversed(live):  # a repeated id names the newest request
            if i.request_id == request_id:
                return i
        for i in reversed(live):
            if i.engine_request_id == request_id:
                return i
        return None

    def active(self) -> list[RequestInfo]:
        with self._lock:
            return sorted(self._active.values(), key=lambda i: i.arrived)

    def record_done(self, entry: dict) -> None:
        with self._lock:
            self._seq += 1
            entry["seq"] = self._seq
            if len(self._recent) == self._recent.maxlen:
                self._recent.popleft()  # the oldest row goes; the newest is always kept
                self._dropped += 1
            self._recent.append(entry)
        modality_metrics.observe(entry)
        self._notify()

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    def missed_since(self, after_seq: int | None) -> int:
        """Finished requests a reader at ``after_seq`` can no longer get: the ring dropped them before it read."""
        if after_seq is None:
            return 0
        with self._lock:
            oldest = self._recent[0].get("seq", 0) if self._recent else self._seq + 1
        return max(0, oldest - after_seq - 1)

    @property
    def latest_seq(self) -> int:
        with self._lock:
            return self._seq

    def recent(self, window_s: float) -> list[dict]:
        cutoff = time.time() - window_s
        with self._lock:
            return [e for e in self._recent if e["t"] >= cutoff]

    def last(self) -> dict | None:
        """The newest finished text request (its tokens and speeds are what the status ``last`` block means); other
        modalities report their latest through each model's ``activity``."""
        with self._lock:
            for e in reversed(self._recent):
                if e.get("modality") in (None, "text") and not e.get("internal"):
                    return dict(e)
        return None

    def recent_entries(
        self,
        limit: int = 100,
        model: str | None = None,
        since: float | None = None,
        after_seq: int | None = None,
    ) -> list[dict]:
        """Newest-first copies of the finished-request ring, at most ``limit``, optionally
        for one model, finished after the epoch ``since`` and with a sequence number above
        ``after_seq`` (the cursor of a reader that follows the ring)."""
        return self.recent_cursor(limit, model, since, after_seq)[0]

    def recent_cursor(
        self,
        limit: int = 100,
        model: str | None = None,
        since: float | None = None,
        after_seq: int | None = None,
    ) -> tuple[list[dict], int]:
        """``recent_entries`` plus the newest sequence number, both from one lock hold: a
        request finishing meanwhile is in neither or in both, so a reader that keeps the
        returned number as its next ``after_seq`` neither skips nor repeats one."""
        with self._lock:
            rows = list(self._recent)
            latest = self._seq
        out: list[dict] = []
        for e in reversed(rows):
            if after_seq is not None and e.get("seq", 0) <= after_seq:
                break  # sequence numbers rise with the ring
            if since is not None and e["t"] <= since:
                break  # the ring is in finish order
            if model is not None and e.get("model") != model:
                continue
            out.append(dict(e))
            if after_seq is None and len(out) >= limit:
                break
        if after_seq is not None and len(out) > limit:
            # More finished since the cursor than one page holds: hand out the OLDEST page and move the cursor only
            # to its newest row, so the next read continues there. Returning the newest page with the global latest
            # skipped everything in between (a reader under load lost 88 of 3000 requests).
            out = out[-limit:]
            return out, int(out[0].get("seq", latest))
        return out, latest

    def clear(self) -> None:
        with self._lock:
            self._active.clear()
            self._recent.clear()
        modality_metrics.ledger.clear()


registry = _Registry()


def cancel_by_id(request_id: str) -> str | None:
    """Cancel a generation by its ``X-Request-Id`` (or engine id): ``"cancelled"``, ``"cancelling"`` (admitted but not yet
    handed to the engine: tokenizing, loading media), or None when it is unknown or finished."""
    from yunshu_engine.request_tracker import get_request_tracker

    if get_request_tracker().cancel(request_id):
        return "cancelled"
    if (info := registry.get(request_id)) is None:
        return None
    info.stop()
    return "cancelling"


def work_of(request_id: str) -> tuple[WorkClass, str | None] | None:
    """The class object and the actor of a live request of any kind, by its ``X-Request-Id`` (or the engine's id)."""
    from yunshu_engine.request_tracker import get_request_tracker

    if (info := registry.get(request_id)) is not None:
        return info.work, info.actor
    if (call := modality_metrics.ledger.get(request_id)) is not None:
        return call.work, call.actor
    if (gen := get_request_tracker().get(request_id)) is not None:
        return gen.cancel_event.work, gen.owner  # type: ignore[attr-defined]
    return None


def waits_for_interactive(work: WorkClass) -> dict[str, str]:
    """Why a background request stands still now, whatever it was doing; empty when it does not."""
    if not work.background or not PRESENCE.interactive_present():
        return {}
    return {
        "queue_reason": "background",
        "queue_detail": "waits until no interactive request is served",
    }


# ── queue / progress ────────────────────────────────────────────────────


def prefill_began(st) -> float:
    """When this request's first prefill atom started (0 = not yet). Admission is earlier: an admitted
    request waits for its turn while other requests' atoms run."""
    if st is None:
        return 0.0
    return getattr(st, "t_prefill_start", 0.0) or (
        0.0
        if getattr(st, "tracks_prefill_start", False)
        else getattr(st, "t_admit", 0.0)
    )


def _remaining_prefill_s(st) -> float:
    """Best-effort seconds of prefill left for one request's stats (0 when unknown)."""
    if st is None:
        return 0.0
    left = max(st.prefill_total - st.prefill_done, 0)
    if left <= 0 or st.t_first:
        return 0.0
    if prefill_began(st) and st.prefill_done > 0:
        rate = st.prefill_done / max(time.perf_counter() - prefill_began(st), 1e-6)
        return left / rate if rate > 0 else 0.0
    rate = recent_rates().get("prefill_tps") or 0.0
    return left / rate if rate > 0 else 0.0


def queue_snapshot(info: RequestInfo) -> tuple[int, float]:
    """(requests ahead of ``info``, lower-bound wait in ms).

    The wait is the prefill still owed by the requests ahead: on the shared GPU thread a new
    request's prefill starts after theirs, so it is a lower bound of the time to its first
    token, not a promise.
    """
    ahead = [
        i
        for i in registry.active()
        if i is not info
        and (i.stats is None or not i.stats.t_first)  # a decoding request is not ahead
        and POLICY.is_ahead(
            info.work.priority, info.arrived, i.work.priority, i.arrived
        )
    ]
    wait = sum(_remaining_prefill_s(i.stats) for i in ahead)
    return len(ahead), round(wait * 1000, 1)


def recent_rates(window_s: float = 300.0) -> dict[str, float | None]:
    """Cold prefill / decode speed of the requests that finished in the last window, token-weighted
    (``modality_metrics.cold_prefill_tps`` / ``decode_tps``), not a mean of per-request rates."""
    rows = registry.recent(window_s)
    return {
        "prefill_tps": modality_metrics.cold_prefill_tps(rows),
        "decode_tps": modality_metrics.decode_tps(rows),
    }


def progress_payload(info: RequestInfo) -> dict:
    """Live state of one request: queued / prefill (with tokens, %, ETA) / decode, and why it stands still if it does."""
    return {**_progress(info), **waits_for_interactive(info.work)}


def _progress(info: RequestInfo) -> dict:
    now = time.perf_counter()
    st = info.stats
    out: dict[str, Any] = {
        "request_id": info.request_id,
        "class": info.work.name,
        "elapsed_s": round(now - info.arrived, 2),
    }
    if st is None:
        ahead, wait_ms = queue_snapshot(info)
        out["phase"] = "queued" if ahead else "starting"
        out["queue_position"] = ahead
        if ahead:
            out["queue_est_wait_ms"] = wait_ms
        return out
    out["phase"] = st.phase
    out["t0_wall"] = round(info.arrived_wall, 3)
    out["offsets_ms"] = phase_offsets_ms(info)
    out["prompt_tokens"] = st.prompt_tokens or (st.prefill_total + st.cached_tokens)
    out["cached_tokens"] = st.cached_tokens
    if st.cache_tier:
        out["cache_tier"] = st.cache_tier
    if st.phase == "queued":
        ahead, wait_ms = queue_snapshot(info)
        out["queue_position"] = ahead
        out["queue_est_wait_ms"] = wait_ms
        if getattr(st, "queue_reason", None):
            out["queue_reason"] = st.queue_reason
            out["queue_detail"] = st.queue_detail
    elif st.phase == "prefill":
        done, total = st.prefill_done, max(st.prefill_total, 1)
        if not getattr(st, "prefill_known", True):
            # The cache hit is not known yet, so any share of the prompt would be wrong and then jump:
            # report no progress rather than a number that is about to change.
            out["percent"] = None
            out["processed_tokens"] = None
            out["tokens_per_second"] = None
            out["eta_s"] = None
        else:
            out["processed_tokens"] = done + st.cached_tokens
            out["percent"] = round(100.0 * done / total, 1)
            rate = _prefill_rate(info, done, now)
            out["tokens_per_second"] = round(rate, 1) if rate else None
            out["eta_s"] = round((total - done) / rate, 1) if rate else None
    else:
        out["completion_tokens"] = st.generated
        if st.phase == "decode" and st.t_first and st.t_last > st.t_first:
            # Same formula as the live aggregate in /v1/yunshu/status.
            rate = live_decode_rate(info, now)
            if rate is not None:
                out["tokens_per_second"] = round(rate, 1)
    return out


LIVE_RATE_WINDOW_S = 5.0


def live_decode_rate(info: RequestInfo, now: float | None = None) -> float | None:
    """Tokens/s of this request over the last few seconds, not since its first token.

    The lifetime average hid everything that matters live: a request that was cut to a
    third of its speed by a peer still read its old average for minutes, so concurrent
    rows looked unfairly split and the total looked higher than the GPU was producing."""
    st = info.stats
    if st is None or not st.t_first or st.generated < 1:
        return None
    if waits_for_interactive(info.work):
        info._gen_samples.clear()  # it stands still: no speed now, and none of the pause afterwards
        return None
    now = time.perf_counter() if now is None else now
    samples = info._gen_samples
    if not samples or samples[-1][1] != st.generated or now - samples[-1][0] >= 0.5:
        samples.append((now, st.generated))
    while len(samples) > 2 and now - samples[1][0] > LIVE_RATE_WINDOW_S:
        samples.pop(0)
    t0, g0 = samples[0]
    if now - t0 < 0.5:
        if st.t_last > st.t_first:
            return float((st.generated - 1) / max(st.decode_s, 1e-6))
        return None
    return float(max(st.generated - g0, 0) / (now - t0))


def _prefill_rate(info: RequestInfo, done: int, now: float) -> float | None:
    """Prefill tokens/s: EMA over successive samples, overall rate as the fallback."""
    st = info.stats
    prev = info._rate
    rate: float | None = None
    if prev is not None and now > prev[0] and done > prev[1]:
        inst = (done - prev[1]) / (now - prev[0])
        rate = inst if not prev[2] else 0.5 * prev[2] + 0.5 * inst
    elif prev is not None:
        rate = prev[2] or None
    if rate is None and st is not None and prefill_began(st) and done > 0:
        rate = done / max(now - prefill_began(st), 1e-6)
    if prev is None or done != prev[1]:
        info._rate = (now, done, rate or 0.0)
    return rate


def progress_comment(info: RequestInfo) -> bytes:
    return (
        ": yunshu-progress "
        + json.dumps(progress_payload(info), separators=(",", ":"))
        + "\n\n"
    ).encode()


# ── per-response stats ──────────────────────────────────────────────────


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1000.0, 1)


def phase_offsets_ms(info: RequestInfo, t_first: float | None = None) -> dict:
    """Phase timestamps as milliseconds after the request arrived (``arrive`` is 0 by
    definition): admitted (``admit``), first prefill atom started (``prefill_start``), first and latest generated
    token, done. A phase not reached yet is None. One monotonic clock, so the lanes of a
    timeline line up exactly; ``t0_wall`` (epoch seconds) anchors them to the wall clock."""
    st = info.stats
    rounds = info.rounds
    # up to the first token it is the first round's story, from there to the last token the last one's
    head = rounds[0] if rounds else st
    if head is not st:
        t_first = head.t_first
    t0 = info.arrived

    def off(t: float | None) -> float | None:
        if not t or t < t0:
            return None
        return round((t - t0) * 1000.0, 1)

    tail = max(rounds, key=lambda r: r.t_last) if rounds else st
    st_first = getattr(tail, "t_first", 0.0) or 0.0
    if t_first is None:
        t_first = st_first or info.t_first_chunk
    return {
        "arrive": 0.0,
        # ``admit``: the engine admitted it; ``prefill_start``: its own first prefill atom began (queue wait
        # and prefill time are measured from here, so concurrent requests do not count peers' prefill as theirs).
        "admit": off(getattr(head, "t_admit", 0.0) or None),
        "prefill_start": off(prefill_began(head) or None),
        "first_token": off(t_first),
        "last_token": off(getattr(tail, "t_last", None) if st_first else None),
        "done": off(info.t_done),
    }


def latency_breakdown(info: RequestInfo) -> dict:
    """Monotonic host durations; unobserved/fused engine stages stay null.

    SSE flush means ASGI send completion, not receipt at the remote client.
    Prefill completion callbacks may fuse the final forward and first sampling;
    we never infer a separate GPU duration from token counts.
    """
    st = info.stats
    marks = {"gateway_receive": info.arrived, **info.latency_marks}
    if st is not None:
        for key, attr in (
            ("engine_submit", "t_submit"),
            ("engine_admit", "t_admit"),
            ("prefill_start", "t_prefill_start"),
            ("prefill_end", "t_prefill_end"),
            ("first_decode", "t_first"),
            ("decode_end", "t_last"),
        ):
            value = getattr(st, attr, 0)
            if value:
                marks[key] = value
        marks.update(getattr(st, "latency_marks", {}))

    def duration(start, end):
        a, b = marks.get(start), marks.get(end)
        return _ms(b - a) if a is not None and b is not None and b >= a else None

    return {
        "milestones_ms": {
            k: _ms(v - info.arrived) for k, v in marks.items() if v >= info.arrived
        },
        "durations_ms": {
            "model_lease": duration("model_lease_start", "model_lease"),
            "media_prepare": duration("media_start", "media_end"),
            "gateway_admit": duration("gateway_receive", "gateway_admit"),
            "engine_queue": duration("engine_submit", "engine_admit"),
            "template_tokenize": duration("template_start", "template_end"),
            "apc_lookup_restore": duration("apc_start", "apc_end")
            if "apc_start" in marks and "apc_end" in marks
            else (getattr(st, "cache_reload_ms", None) if st is not None else None),
            "prefill": duration("prefill_start", "prefill_end"),
            "first_decode": duration("prefill_end", "first_decode"),
            "decode": duration("first_decode", "decode_end"),
            "sse_first_flush": duration("first_decode", "sse_first_flush"),
        },
        "clock": "perf_counter",
        "flush_boundary": "asgi_send_complete",
    }


def _itl_ms(st: Any) -> dict | None:
    n = int(getattr(st, "itl_n", 0) or 0)
    if not n:
        return None
    return {
        "max": _ms(st.itl_max),
        "p95": _ms(st.itl_p95()),
        "n": n,
    }


def build_stats(info: RequestInfo, usage: dict | None = None) -> dict:
    """The ``x_yunshu`` object: TTFT, prefill / decode speed, cache hits, speculation, queue wait."""
    now = time.perf_counter()
    end = info.t_done or now
    st = info.stats
    usage = usage or info.usage or {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if st is not None:
        if prompt_tokens is None:
            prompt_tokens = st.prompt_tokens or None
        if completion_tokens is None:
            completion_tokens = st.generated
        if not cached:
            cached = st.cached_tokens
    cached = int(cached or 0)

    t_first = st.t_first if st is not None and st.t_first else None
    if t_first is None and info.t_first_chunk is not None:
        t_first = info.t_first_chunk
    rounds = info.rounds
    # what the caller waited for is the first round's first token
    head = rounds[0] if rounds else st
    t_heard = head.t_first if rounds else t_first
    ttft = (t_heard - info.arrived) if t_heard is not None else None
    began = prefill_began(st) if st is not None else 0.0
    head_began = prefill_began(head) if head is not None else 0.0
    queue_wait = (
        (head_began - head.t_submit)
        if head is not None and head_began and head.t_submit
        else None
    )
    prepare_wait = 0.0
    if queue_wait is not None:
        # before it could be submitted the request was prepared on the MLX thread: the wait for that thread is part of
        # the queue time, and so none of ``gateway_ms``
        marks = info.latency_marks
        if (asked := marks.get("prepare_queued")) is not None:
            prepare_wait = max(0.0, marks.get("template_start", asked) - asked)
            queue_wait += prepare_wait
    prefill_s = (
        (t_first - began)
        if (st is not None and began and t_first is not None)
        else None
    )
    fresh = (prompt_tokens - cached) if prompt_tokens is not None else None
    if rounds and (len(rounds) > 1 or rounds[0] is not st):
        prefill_s = sum(max(0.0, r.t_first - prefill_began(r)) for r in rounds)
        fresh = sum(max(0, r.prompt_tokens - r.cached_tokens) for r in rounds)
    prefill_tps = (
        round(fresh / prefill_s, 1)
        if (prefill_s and prefill_s > 0 and fresh and fresh > 0)
        else None
    )
    t_last = st.t_last if st is not None and st.t_last else end
    # (the time it stood still for other requests is no speed of its own)
    decode_s = (
        max(0.0, t_last - t_first - getattr(st, "stood_s", 0.0))
        if t_first is not None
        else None
    )
    # An adopted orphan replays tokens decoded before this request arrived; they are no speed.
    live_tokens = (completion_tokens or 0) - int(getattr(st, "replayed", 0) or 0)
    decoded = live_tokens - 1
    if rounds and (len(rounds) > 1 or rounds[0] is not st):
        # ``completion_tokens`` counts every round: over the last round's time alone, a reply that searched four times
        # was given 263 tok/s for a model that writes 140 (12-31)
        decode_s = sum(r.decode_s for r in rounds)
        # Adoption already rebases RunStats.generated to newly decoded tokens.
        decoded = sum(
            max(0, r.generated - 1)
            for r in rounds
        )
    decode_tps = (
        round(decoded / decode_s, 1)
        if (decode_s and decode_s > 0 and decoded > 0)
        else None
    )
    spec = None
    if st is not None and st.spec_mode:
        spec = {
            "mode": st.spec_mode,
            "drafted": st.spec_drafted or None,
            "accepted": st.spec_accepted if st.spec_drafted else None,
            "acceptance_rate": (
                round(st.spec_accepted / st.spec_drafted, 3)
                if st.spec_drafted
                else None
            ),
        }
    if spec is not None:
        from yunshu_engine.spec_metrics import depth_rows

        spec["per_depth"] = depth_rows(st)
        spec["position_basis"] = "depth"
    if spec is not None and getattr(st, "spec_block", None):
        spec["block_size"] = st.spec_block
    if spec is not None and st.spec_rounds:
        spec["rounds"] = st.spec_rounds
        if st.spec_copy_rounds:
            spec["copy"] = {
                "rounds": st.spec_copy_rounds,
                "tokens": st.spec_copy_tokens,
            }
    out: dict[str, Any] = {
        "request_id": info.request_id,
        "model": served_model(
            info.registry, getattr(info.gen, "model", None) or info.model
        ),
        "class": info.work.name,
        "reasons": {
            "cache": getattr(st, "cache_reason", None),
            "spec": _spec_reason(st),
            **(
                {"spec_details": list(st.spec_details)}
                if getattr(st, "spec_details", ())
                else {}
            ),
            "queue": (
                {
                    "reason": "memory",
                    "waited_ms": st.extra["memory_wait_ms"],
                }
                if st is not None
                and getattr(st, "extra", {}).get("memory_wait_ms") is not None
                else None
            ),
        },
        "structured_output": getattr(st, "structured_output", None)
        or info.structured_output
        or {
            "requested": False,
            "enforced": False,
            "engine": None,
            "grammar_backend": None,
            "reason": "not_requested",
        },
        "latency": latency_breakdown(info),
        # every stage between admission and the first token (keys are whatever the engine measured)
        "turn_stages_ms": getattr(st, "turn_stages", None),
        # this request's inter-token gaps as the engine handed tokens out (max exact, p95 bucketed)
        "itl_ms": _itl_ms(st),
        "queue_wait_ms": _ms(queue_wait),
        # The TTFT in three parts that do not overlap: what the gateway spent before it handed the
        # request to the engine (auth, request class, template, the model lease, any maintenance
        # pause), the engine's own queue wait (which contains the prefix take), and the prefill.
        # One served request of 12-26 tiles exactly: 226186.7 + 11490.7 + 1181.3 against a
        # 238858.6 ms TTFT, and 185.5 s of the first part was a pause it waited out.
        # ``wait_ms`` and ``restore_ms`` are parts OF those two, not more of the TTFT: the turns of
        # OTHER rows this request's own prefill atoms waited between (the round driver interleaves
        # rows, so this is inside the prefill), and the time its prefix took out of the RAM / SSD
        # tier (the engine's own number, the measurement ``cache.reload_ms`` reports, inside the
        # queue wait). ``paused_ms`` is inside the gateway part. None when not observed.
        "gateway_ms": (
            _ms(head.t_submit - info.arrived - prepare_wait)
            if head is not None and head.t_submit
            else None
        ),
        "wait_ms": _ms(getattr(st, "wait_s", 0.0)) if st is not None else None,
        "restore_ms": (
            round(st.cache_reload_ms, 1)
            if st is not None and st.cache_reload_ms is not None
            else None
        ),
        "paused_ms": _ms((info.scope_state or {}).get("paused_s")),
        **({"load_ms": round(info.load_ms, 1)} if info.load_ms is not None else {}),
        "ttft_ms": _ms(ttft),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        # Prefix-cache provenance: which tier served the cached tokens ("ram", "ssd" or
        # "none"), how many, and how long the lookup (an SSD reload included) took.
        "cache": {
            "tier": (st.cache_tier if st is not None and st.cache_tier else None)
            or ("ram" if cached else "none"),
            "cached_tokens": cached,
            "reload_ms": (
                round(st.cache_reload_ms, 1)
                if st is not None and st.cache_reload_ms is not None
                else None
            ),
            # the storage tier (volume) an "ssd" hit came from, when more than one is configured
            **(
                {"device": st.cache_device}
                if st is not None and getattr(st, "cache_device", None)
                else {}
            ),
        },
        "prefill_ms": _ms(prefill_s),
        "prefill_tokens": fresh if fresh is not None and fresh > 0 else None,
        "prefill_tps": prefill_tps,
        "completion_tokens": completion_tokens,
        "decode_ms": _ms(decode_s),
        "decode_tokens": decoded if decode_tps is not None else None,
        "decode_tps": decode_tps,
        "total_ms": _ms(end - info.arrived),
        "t0_wall": round(info.arrived_wall, 3),
        "offsets_ms": {
            **phase_offsets_ms(info, t_first),
            # build_stats runs before t_done is stamped on some paths: ``end`` is the same
            # instant ``total_ms`` measures.
            "done": _ms(end - info.arrived),
        },
        "speculative": spec,
        # llama.cpp `timings` field names, for tools that already read them.
        "timings": {
            "cache_n": cached,
            "prompt_n": fresh,
            "prompt_ms": _ms(prefill_s),
            "prompt_per_second": prefill_tps,
            "predicted_n": completion_tokens,
            "predicted_ms": _ms(decode_s),
            "predicted_per_second": decode_tps,
        },
    }
    from yunshu_engine.telemetry.sampler import get as get_telemetry

    telemetry = get_telemetry()
    if telemetry is not None and st is not None:
        st.energy = telemetry.receipt(st)
        out["energy"] = st.energy
    else:
        out["energy"] = {
            "state": "unknown",
            "reason": "telemetry disabled or engine timing unavailable",
        }
    if info.cancel_requested or getattr(info.gen, "cancelled", False):
        out["cancelled"] = True
    if info.context_policy:
        out["context_policy"] = info.context_policy
    if info.budget:
        out["budget"] = info.budget
    if info.sampling:
        out["sampling"] = info.sampling
    if info.deadline_ms is not None:
        out["deadline_ms"] = info.deadline_ms
    if info.ignored_fields:
        out["ignored_fields"] = list(info.ignored_fields)
    if info.tool_calls_not_delivered:
        out["tool_calls_not_delivered"] = info.tool_calls_not_delivered
    if getattr(st, "stopped_by", None):
        out["stopped_by"] = st.stopped_by
    return out


def note_ignored(req: Any, fields: tuple[str, ...]) -> None:
    """Record which of ``fields`` the request set although this route does not act on them: they appear as
    ``x_yunshu.ignored_fields`` and ``X-Yunshu-Ignored-Fields``, so a client can see an accepted-but-unused field."""
    names = [f for f in fields if getattr(req, f, None) is not None]
    if not names:
        return
    mark_ignored(*names)


def mark_ignored(*names: str) -> None:
    """Merge ignored fields across the adapters and the common generation route."""
    info = cast(RequestInfo | None, current_request_info.get())
    if info is not None:
        info.ignored_fields = list(
            dict.fromkeys([*(info.ignored_fields or []), *names])
        )
    state = _scope_state.get()
    if state is not None:
        state["ignored_fields"] = list(
            dict.fromkeys([*state.get("ignored_fields", []), *names])
        )


_scope_state: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "yunshu_scope_state", default=None
)  # the ASGI state of the request being served (every route, tracked or not)


def reserve_quota(max_tokens: int | None) -> None:
    """Hold the request's ``max_tokens`` against its API key's ``tokens_per_day`` while it runs (once per HTTP request),
    so concurrent requests and one long ``max_tokens`` cannot overshoot the quota. The middleware settles the hold
    when the request ends. 429 when the key has no room. A no-op without a key or a token quota."""
    from yunshu_engine.request_tracker import current_request_info

    info = cast(RequestInfo | None, current_request_info.get())
    key_id = (info.scope_state or {}).get("api_key_id") if info is not None else None
    if info is None or not key_id or info.quota_reserved or not max_tokens:
        return
    from fastapi import HTTPException

    from .security.key_store import get_store
    from .security.principal import QuotaExceededError

    try:
        info.quota_reserved = get_store().reserve(key_id, int(max_tokens))
    except QuotaExceededError as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        ) from None


def approx_tokens(text: str | None) -> int:
    """About four characters per token: what routes with no tokenizer (audio text, Tavily results) count."""
    return (len(text) + 3) // 4 if text else 0


def account_tokens(prompt: int = 0, completion: int = 0) -> None:
    """Count tokens of a route that has no ``record_done`` (embeddings, audio, Tavily) against the request's key."""
    key_id = (_scope_state.get() or {}).get("api_key_id")
    if key_id and (prompt or completion):
        from .security.key_store import get_store

        get_store().account(key_id, int(prompt), int(completion))


_ROUNDS = "yunshu_usage_rounds"


def request_state() -> dict:
    """The ASGI state of the request being served (empty outside one)."""
    return _scope_state.get() or {}


def note_round(state: Any, *, charge_prompt: bool = True) -> None:
    """Remember one engine generation of the current request (every route's output passes
    through here): its usage is charged to the API key when the request ends. ``state`` is the
    pipeline's running totals, read then, so a client that leaves mid-stream is charged for what
    the engine had reported. ``charge_prompt`` False: a further choice of the same prompt (n>1)."""
    scope_state = _scope_state.get()
    if scope_state is not None:
        scope_state.setdefault(_ROUNDS, []).append((state, charge_prompt))


def begin_background_charges(key_id: str | None) -> dict:
    """A fresh usage record for a generation that outlives its request (the queued reply's
    request has already settled)."""
    scope_state = {"api_key_id": key_id}
    _scope_state.set(scope_state)
    return scope_state


def account_rounds(scope_state: dict) -> bool:
    """Charge the key with every generation noted in ``scope_state``, once. True when there was
    one (the caller then has nothing else of its own to count)."""
    rounds = scope_state.pop(_ROUNDS, None)
    if not rounds:
        return False
    key_id = scope_state.get("api_key_id")
    prompt = sum(s.prompt_tokens for s, charge in rounds if charge)
    cached = sum(s.cached_tokens for s, charge in rounds if charge)
    completion = sum(s.completion_tokens for s, _ in rounds)
    if key_id and (prompt or completion or cached):
        from .security.key_store import get_store

        get_store().account(key_id, int(prompt), int(completion), int(cached))
    return True


def stats_headers(stats: dict, info: RequestInfo) -> list[tuple[bytes, bytes]]:
    """Compact ``X-Yunshu-*`` headers for a non-streaming response."""
    pairs: list[tuple[str, Any]] = [
        ("X-Yunshu-Queue-Wait-Ms", stats.get("queue_wait_ms")),
        ("X-Yunshu-TTFT-Ms", stats.get("ttft_ms")),
        ("X-Yunshu-Prefill-Tps", stats.get("prefill_tps")),
        ("X-Yunshu-Decode-Tps", stats.get("decode_tps")),
        ("X-Yunshu-Cached-Tokens", stats.get("cached_tokens")),
        ("X-Yunshu-Cache-Tier", (stats.get("cache") or {}).get("tier")),
        ("X-Yunshu-Cache-Reload-Ms", (stats.get("cache") or {}).get("reload_ms")),
        ("X-Yunshu-Total-Ms", stats.get("total_ms")),
    ]
    if stats.get("cancelled"):
        pairs.append(("X-Yunshu-Cancelled", "true"))
    cp = stats.get("context_policy")
    if cp:
        pairs.append(("X-Yunshu-Context-Policy", context_policy_header(cp)))
    if stats.get("ignored_fields"):
        pairs.append(("X-Yunshu-Ignored-Fields", ",".join(stats["ignored_fields"])))
    spec = stats.get("speculative")
    if spec:
        pairs.append(("X-Yunshu-Spec", spec.get("mode")))
        pairs.append(("X-Yunshu-Spec-Acceptance", spec.get("acceptance_rate")))
    return [(k.lower().encode(), str(v).encode()) for k, v in pairs if v is not None]


def context_policy_header(cp: dict) -> str:
    """One header line for a context-policy report: ``importance_aware; removed=3 messages
    (2 user turns); tokens=9000->4000``."""
    turns = (cp.get("removed_roles") or {}).get("user", 0)
    return (
        f"{cp.get('policy')}; removed={cp.get('messages_removed', 0)} messages "
        f"({turns} user turns); tokens={cp.get('tokens_before')}->"
        f"{cp.get('tokens_after')}"
    )


def queue_headers(info: RequestInfo) -> list[tuple[bytes, bytes]]:
    return [
        (b"x-yunshu-queue-position", str(info.queue_position).encode()),
        (b"x-yunshu-queue-est-wait-ms", str(info.queue_est_wait_ms).encode()),
    ]


def finish_of(run_stats, ending: str | None = None) -> str | None:
    """Why the generation ended, for logs. What the client was told wins: ``ending`` of the
    gateway's output state (a reply cut by a limit or with a lost call is ``length``). Without it
    a stop string ends the reply above the runner, which drops the row and records no reason."""
    if ending == "truncated":
        return "length"
    if ending == "stop_string":
        return "stop"
    if getattr(run_stats, "stop_string_hit", False):
        return "stop"
    return getattr(run_stats, "finish_reason", None)


def _note_reply(info: RequestInfo, stats: dict) -> None:
    """Tell the memory ledger whether an agent will come back to this model (its reply ended with calls the client runs). A background
    request or one the client gave up on says nothing."""
    manager = getattr(info.registry, "model_manager", None)
    model = getattr(info.gen, "model", None) or info.model
    if (
        manager is None
        or model is None
        or stats.get("cancelled")
        or info.work.background
    ):
        return
    manager.note_reply(
        model,
        int(stats.get("prompt_tokens") or 0),
        goes_on=info.client_runs_tools,
    )


def record_done(info: RequestInfo, stats: dict) -> None:
    from yunshu_engine.telemetry.sampler import get as get_telemetry

    _note_reply(info, stats)

    telemetry = get_telemetry()
    if telemetry is not None:
        telemetry.record(stats.get("energy") or {})
    draft_watch.observe(
        served_model(info.registry, getattr(info.gen, "model", None) or info.model),
        stats.get("speculative"),
    )
    registry.record_done(
        {
            "t": time.time(),
            "request_id": info.request_id,
            "model": served_model(
                info.registry, getattr(info.gen, "model", None) or info.model
            ),
            "model_alias": (getattr(info.gen, "model", None) or info.model),
            # whose request it was: the requests view shows a key only its own
            "actor": info.actor,
            "class": stats.get("class"),
            "speculative": stats.get("speculative"),
            "turn_stages_ms": stats.get("turn_stages_ms"),
            "itl_ms": stats.get("itl_ms"),
            "cache": stats.get("cache"),
            "structured_output": stats.get("structured_output"),
            "reasons": stats.get("reasons"),
            "prompt_tokens": stats.get("prompt_tokens") or 0,
            "completion_tokens": stats.get("completion_tokens") or 0,
            "cached_tokens": stats.get("cached_tokens") or 0,
            "prefill_tokens": stats.get("prefill_tokens"),
            "prefill_ms": stats.get("prefill_ms"),
            "prefill_tps": stats.get("prefill_tps"),
            "decode_tokens": stats.get("decode_tokens"),
            "decode_ms": stats.get("decode_ms"),
            "decode_tps": stats.get("decode_tps"),
            "ttft_ms": stats.get("ttft_ms"),
            # Console finished-request ring (GET /v1/yunshu/requests/recent): numbers and
            # enums only, never prompt text.
            "path": info.path,
            "status": info.status or None,
            "finish_reason": finish_of(getattr(info.gen, "stats", None), info.ending),
            "stream": info.stream,
            "tool_calls_parsed": info.tool_calls_parsed,
            "tool_markup_failed": info.tool_markup_failed,
            "t0_wall": stats.get("t0_wall"),
            "offsets_ms": stats.get("offsets_ms"),
            "queue_wait_ms": stats.get("queue_wait_ms"),
            "cancelled": bool(stats.get("cancelled")),
            "latency": stats.get("latency"),
            "energy": stats.get("energy"),
            # our own probe: listed like any request, left out of latency and hit rate figures
            **({"internal": True} if info.internal else {}),
        }
    )
    with contextlib.suppress(Exception):
        # One line per response for post-hoc diagnosis of "the turn ended without a tool call":
        # why generation stopped and what the tool parser found (no prompt or output text).
        _log.info(
            "response_done path=%s stream=%s finish_reason=%s completion_tokens=%s "
            "tool_calls_parsed=%s tool_markup_failed=%s",
            info.path,
            info.stream,
            finish_of(getattr(info.gen, "stats", None), info.ending),
            stats.get("completion_tokens") or 0,
            info.tool_calls_parsed,
            info.tool_markup_failed,
        )
    with contextlib.suppress(Exception):
        from . import serve_log

        serve_log.record(info, stats, concurrency_end=len(registry.active()) + 1)


# ── ASGI middleware ─────────────────────────────────────────────────────


def _is_usage_event(obj: dict) -> bool:
    return bool(obj.get("usage")) and not obj.get("choices")


def _has_content(obj: dict) -> bool:
    for ch in obj.get("choices") or []:
        d = ch.get("delta") or {}
        if (
            d.get("content")
            or d.get("reasoning_content")
            or d.get("reasoning")
            or d.get("tool_calls")
        ):
            return True
        if ch.get("text"):
            return True
    return False


# ── stats on the wire: stamped on the typed event by the output encoders ─────────


_CLIENT_CALLS = frozenset(
    {
        "function_call",
        "custom_tool_call",
        "computer_call",
        "local_shell_call",
        "shell_call",
    }
)


def _note_finish(info: RequestInfo, kind: str, obj: dict) -> None:
    """Whether the reply ends with tool calls handed to the client, from the finish the client reads (a stream event or
    the whole body). The last one counts: a request whose tools the server runs has a finish for every round."""
    if kind == "chat":
        for ch in obj.get("choices") or []:
            if why := ch.get("finish_reason"):
                info.client_runs_tools = why == "tool_calls"
    elif kind == "anthropic":
        why = obj.get("stop_reason") or (obj.get("delta") or {}).get("stop_reason")
        if why:
            info.client_runs_tools = why == "tool_use"
    else:
        items = (obj.get("response") or obj).get("output") or []
        # a call the server ran has its output beside it
        ran = {i.get("call_id") for i in items if "output" in str(i.get("type"))}
        info.client_runs_tools = any(
            (
                i.get("type") in _CLIENT_CALLS
                or (
                    i.get("type") == "tool_search_call"
                    and i.get("execution") == "client"
                )
            )
            and i.get("call_id") not in ran
            for i in items
        )


def _stamp_usage(info: RequestInfo, kind: str, obj: dict, usage: dict) -> dict:
    """Put ``x_yunshu`` in a finished response's usage: top level for chat (the object carries
    the usage), inside the usage object for Messages / Responses (extra fields there are
    tolerated by the SDK models). Returns the stats."""
    if "x_yunshu" in (obj if kind == "chat" else usage):
        # stamped upstream
        return cast(dict, (obj if kind == "chat" else usage)["x_yunshu"])
    if kind == "chat":
        info.usage = usage
        info.t_done = time.perf_counter()
        obj["x_yunshu"] = build_stats(info, usage)
        info.stats_sent = True
        return cast(dict, obj["x_yunshu"])
    norm = normalize_usage(usage)
    if info.stats is not None:
        norm.pop("prompt_tokens", None)  # the engine's own count is exact
    info.usage = norm or info.usage
    info.t_done = time.perf_counter()
    usage["x_yunshu"] = build_stats(info, norm)
    info.stats_sent = True
    return cast(dict, usage["x_yunshu"])


def stamp_body(info: RequestInfo, kind: str, obj: dict) -> dict:
    """The non-stream JSON response body (middleware, which owns the content-length)."""
    _note_finish(info, kind, obj)
    if kind == "chat":
        return _stamp_usage(info, kind, obj, obj.get("usage") or {})
    return _stamp_usage(info, kind, obj, obj["usage"])


def stamp_event(obj: dict) -> None:
    """First-token timing and the ``x_yunshu`` stats for one stream event, in place.

    Called by every protocol's SSE serializer on the event dict it is about to write, so the
    wire carries the stats without anything re-reading finished bytes. A no-op outside a
    tracked generation request."""
    info = current_request_info.get()
    if not isinstance(info, RequestInfo) or info.path not in STATS_PATHS:
        return
    kind = dialect(info.path)
    t = obj.get("type")
    if kind == "chat":
        if info.t_first_chunk is None and _has_content(obj):
            info.t_first_chunk = time.perf_counter()
        _note_finish(info, kind, obj)
        if _is_usage_event(obj):
            _stamp_usage(info, kind, obj, obj["usage"])
    elif kind == "anthropic":
        if info.t_first_chunk is None and t == "content_block_delta":
            info.t_first_chunk = time.perf_counter()
        if t == "message_delta":
            _note_finish(info, kind, obj)
        if t == "message_delta" and isinstance(obj.get("usage"), dict):
            _stamp_usage(info, kind, obj, obj["usage"])
    else:
        if info.t_first_chunk is None and t in _RESPONSES_DELTAS:
            info.t_first_chunk = time.perf_counter()
        if t in _RESPONSES_TERMINAL:
            _note_finish(info, kind, obj)
            u = (obj.get("response") or {}).get("usage")
            if isinstance(u, dict):
                _stamp_usage(info, kind, obj, u)


def stats_comment() -> str:
    """The ``: yunshu-stats`` comment frame a chat stream sends just before ``[DONE]`` when no
    usage chunk carried the stats (the client did not ask for usage); ``""`` otherwise."""
    info = current_request_info.get()
    if (
        not isinstance(info, RequestInfo)
        or info.path not in STATS_PATHS
        or dialect(info.path) != "chat"
        or info.stats_sent
    ):
        return ""
    info.t_done = time.perf_counter()
    info.stats_sent = True
    return (
        ": yunshu-stats "
        + json.dumps(build_stats(info), separators=(",", ":"))
        + "\n\n"
    )


class YunshuExtensionsMiddleware:
    """Pure-ASGI layer (does not buffer streams) adding the extensions listed above."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        downstream_send = send

        async def identified_send(message):
            if message["type"] == "http.response.start":
                headers = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.lower() != b"x-yunshu-server"
                ]
                headers.append((b"x-yunshu-server", b"yunshu"))
                ignored = scope.get("state", {}).get("ignored_fields")
                if ignored and not any(
                    k.lower() == b"x-yunshu-ignored-fields" for k, _ in headers
                ):
                    headers.append(
                        (b"x-yunshu-ignored-fields", ",".join(ignored).encode())
                    )
                message = {**message, "headers": headers}
            await downstream_send(message)

        send = identified_send
        raw_headers = dict(scope.get("headers") or [])
        request_id = sanitize_request_id(raw_headers.get(b"x-request-id"))
        request_id = request_id or new_request_id()
        scope.setdefault("state", {})["request_id"] = request_id
        path = scope.get("path", "")
        tracked = scope.get("method") == "POST" and path in TRACKED_PATHS
        modality = (
            modality_metrics.MODALITY_PATHS.get(path)
            if scope.get("method") == "POST"
            else None
        )
        info = RequestInfo(request_id, scope.get("method", ""), path)
        info.internal = is_internal_probe(scope)
        info.scope_state = scope.setdefault("state", {})
        info.registry = (
            getattr(scope["app"].state, "registry", None) if "app" in scope else None
        )
        if tracked:
            from .serve_log import client_family

            info.client = client_family(
                raw_headers.get(b"user-agent", b"").decode("latin-1")
            )
            info.cache_store = not cache_store_off(
                raw_headers.get(CACHE_STORE_HEADER.lower().encode())
            )
            refused = self._refuse(info, raw_headers)
            info.latency_marks["gateway_admit"] = time.perf_counter()
            if refused is not None:
                await refused(scope, receive, send)
                return
        tokens = [
            (current_request_id, current_request_id.set(request_id)),
            (current_class, current_class.set(info.work)),
            (_scope_state, _scope_state.set(info.scope_state)),
        ]
        call = None
        if modality is not None:
            call = modality_metrics.Call(
                request_id, modality, path, work=info.work, scope_state=info.scope_state
            )
            modality_metrics.ledger.begin(call)
            tokens.append(
                (modality_metrics.current_call, modality_metrics.current_call.set(call))
            )
            tokens.append((busy_sink, busy_sink.set(call.add_engine_s)))
        if tracked:
            info.queue_position, info.queue_est_wait_ms = queue_snapshot(info)
            registry.add(info)
            info.concurrency_start = len(registry.active())
            tokens.append((current_request_info, current_request_info.set(info)))
        try:
            await self._serve(scope, receive, send, info, tracked)
        finally:
            info.t_done = time.perf_counter()
            info.api_key_id = (scope.get("state") or {}).get("api_key_id")
            if info.api_key_id and info.status >= 400:
                with contextlib.suppress(Exception):
                    from .security.key_store import get_store

                    get_store().account(info.api_key_id, error=True)
            if call is not None:
                modality_metrics.ledger.end(call)
                with contextlib.suppress(Exception):
                    entry = modality_metrics.finished_entry(
                        call, info.status, served_model(info.registry, call.model)
                    )
                    if entry is not None:
                        entry["actor"] = info.actor
                        registry.record_done(entry)
            stats = None
            if tracked:
                registry.remove(info)
                if info.status == 200 and path in STATS_PATHS:
                    with contextlib.suppress(Exception):
                        stats = build_stats(info)
                        record_done(info, stats)
                elif path in STATS_PATHS:
                    # a refused request, and one whose client left before any reply, are in the log too
                    with contextlib.suppress(Exception):
                        from . import serve_log

                        serve_log.record(info, {})
            with contextlib.suppress(Exception):
                # tokens per key: every generation of the request, on any route; a reply no
                # engine round produced is counted from its own usage
                if (
                    not account_rounds(info.scope_state)
                    and stats is not None
                    and info.api_key_id
                ):
                    from .security.key_store import get_store

                    get_store().account(
                        info.api_key_id,
                        int(stats.get("prompt_tokens") or 0),
                        int(stats.get("completion_tokens") or 0),
                        int(stats.get("cached_tokens") or 0),
                    )
            if info.quota_reserved:
                with contextlib.suppress(Exception):
                    from .security.key_store import get_store

                    get_store().unreserve(info.api_key_id, info.quota_reserved)
                info.quota_reserved = 0
            for var, tok in reversed(tokens):
                with contextlib.suppress(ValueError):
                    var.reset(tok)

    @staticmethod
    def _refuse(info: RequestInfo, raw_headers: dict):
        """The error response to send instead of serving this request, or None to serve it:
        a malformed deadline header (400), a full server (429) or memory pressure (503)."""
        from .admission import DEADLINE_HEADER, admit, parse_deadline_ms
        from .error_envelope import format_error_response
        from .request_class import says_background

        rid = {REQUEST_ID_HEADER: info.request_id}
        try:
            info.deadline_ms = parse_deadline_ms(
                raw_headers.get(DEADLINE_HEADER.encode())
            )
        except ValueError as exc:
            return format_error_response(
                info.path,
                str(exc),
                400,
                code="invalid_deadline",
                request_id=info.request_id,
                extra_headers=rid,
            )
        # the queue limit holds for each class on its own (a key's class is not known before auth)
        background = says_background(raw_headers)
        ahead, wait_ms = queue_snapshot(info)
        peers = [i for i in registry.active() if i.work.background == background]
        refusal = admit(len(peers), wait_ms, background=background)
        if refusal is None:
            return None
        return format_error_response(
            info.path,
            refusal.message,
            refusal.status,
            code=refusal.code,
            retry_after=refusal.retry_after,
            request_id=info.request_id,
            x_yunshu=refusal.detail,
            extra_headers={
                **rid,
                "X-Yunshu-Queue-Position": str(ahead),
                "X-Yunshu-Queue-Est-Wait-Ms": str(wait_ms),
            },
        )

    async def _serve(self, scope, receive, send, info: RequestInfo, tracked: bool):
        send_lock = asyncio.Lock()
        state: dict[str, Any] = {
            "mode": "pass",  # pass | sse | json
            "start": None,
            "body": bytearray(),
            "done": False,
            "task": None,
            "committed": False,  # the response start has gone out
            "swallow": False,  # the deadline answered for the app: drop what it sends
            "events": 0,  # SSE events forwarded (the Responses sequence number)
        }
        rid_header = (REQUEST_ID_HEADER.lower().encode(), info.request_id.encode())
        stats_path = info.path in STATS_PATHS
        kind = dialect(info.path)

        async def emit(message) -> None:
            async with send_lock:
                await send(message)

        async def progress_loop() -> None:
            interval = settings.get("YUNSHU_PROGRESS_INTERVAL_S") or 0.0
            if interval <= 0:
                return
            while not state["done"] and info.t_first_chunk is None:
                await asyncio.sleep(interval)
                st = info.stats
                if state["done"] or info.t_first_chunk is not None:
                    return
                if st is not None and st.phase in ("decode", "done"):
                    return
                try:
                    await emit(
                        {
                            "type": "http.response.body",
                            "body": progress_comment(info),
                            "more_body": True,
                        }
                    )
                except Exception:
                    return

        async def deadline_loop() -> None:
            from .admission import (
                deadline_message,
                deadline_stream_event,
            )
            from .error_envelope import format_error_response

            assert info.deadline_ms is not None
            left = info.deadline_ms / 1000.0 - (time.perf_counter() - info.arrived)
            await asyncio.sleep(max(left, 0.0))
            if state["done"] or state["swallow"]:
                return
            info.deadline_exceeded = True
            # Stop the generation wherever it is: queued (applied when it registers) or running.
            info.stop()
            state["swallow"] = True
            state["done"] = True
            if state["committed"]:
                await emit(
                    {
                        "type": "http.response.body",
                        "body": deadline_stream_event(
                            kind, info.deadline_ms, info.request_id, state["events"]
                        ),
                        "more_body": True,
                    }
                )
                # End the response only once the app has wound down (its generators close
                # and release their request): completing it first lets the layers above
                # cancel the app mid-iteration, leaving its body generator unfinalized.
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(app_done.wait(), _DEADLINE_GRACE_S)
                await emit(
                    {"type": "http.response.body", "body": b"", "more_body": False}
                )
                return
            info.status = 504
            resp = format_error_response(
                info.path,
                deadline_message(info.deadline_ms),
                504,
                code="deadline_exceeded",
                request_id=info.request_id,
                x_yunshu={
                    "reason": "deadline_exceeded",
                    "deadline_ms": info.deadline_ms,
                },
                extra_headers={REQUEST_ID_HEADER: info.request_id},
            )
            await resp(scope, receive, emit)

        async def wrapped_send(message) -> None:
            if state["swallow"]:
                return
            mtype = message["type"]
            if mtype == "http.response.start":
                info.status = int(message["status"])
                headers = list(message.get("headers") or [])
                ctype = b""
                for k, v in headers:
                    if k.lower() == b"content-type":
                        ctype = v.lower()
                headers = [(k, v) for k, v in headers if k.lower() != rid_header[0]]
                headers.append(rid_header)
                if (
                    tracked
                    and info.status == 200
                    and ctype.startswith(b"text/event-stream")
                ):
                    info.stream = True
                    if stats_path:
                        state["mode"] = "sse"
                    headers.extend(queue_headers(info))
                    state["task"] = asyncio.create_task(progress_loop())
                elif (
                    tracked
                    and stats_path
                    and info.status == 200
                    and ctype.startswith(b"application/json")
                ):
                    state["mode"] = "json"
                    state["start"] = {**message, "headers": headers}
                    return
                elif tracked:
                    headers.extend(queue_headers(info))
                state["committed"] = True
                await emit({**message, "headers": headers})
                return
            if mtype != "http.response.body":
                await emit(message)
                return
            mode = state["mode"]
            more = message.get("more_body", False)
            if not more and not _client_gone(scope):
                state["complete"] = True
            if mode == "sse":
                body = message.get("body", b"")
                if body:
                    state["events"] += body.count(b"\n\n")
                if not more:
                    state["done"] = True
                await emit(message)
                if info.t_first_chunk is not None:
                    info.latency_marks.setdefault(
                        "sse_first_flush", time.perf_counter()
                    )
                return
            if mode == "json":
                state["body"] += message.get("body", b"")
                if more:
                    return
                body = bytes(state["body"])
                start = state["start"]
                headers = [
                    (k, v)
                    for k, v in start["headers"]
                    if k.lower() != b"content-length"
                ]
                try:
                    obj = json.loads(body)
                except ValueError:
                    obj = None
                if kind == "chat":
                    ok = isinstance(obj, dict) and (
                        obj.get("usage") or obj.get("choices")
                    )
                else:
                    ok = (
                        isinstance(obj, dict)
                        and obj.get("type", obj.get("object"))
                        in ("message", "response")
                        and isinstance(obj.get("usage"), dict)
                    )
                if ok:
                    stats = stamp_body(info, kind, obj)
                    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                    headers.extend(stats_headers(stats, info))
                headers.extend(queue_headers(info))
                headers.append((b"content-length", str(len(body)).encode()))
                state["committed"] = True
                state["done"] = True
                await emit({**start, "headers": headers})
                await emit({"type": "http.response.body", "body": body})
                return
            if not more:
                state["done"] = True
            await emit(message)

        app_done = asyncio.Event()
        deadline_task = (
            asyncio.create_task(deadline_loop())
            if info.deadline_ms is not None
            else None
        )

        def set_server_deadline(ms: int) -> None:
            nonlocal deadline_task
            if info.deadline_ms is not None and info.deadline_ms <= ms:
                return
            if deadline_task is not None:
                deadline_task.cancel()
            info.deadline_ms = ms
            deadline_task = asyncio.create_task(deadline_loop())

        scope["yunshu_set_server_deadline"] = set_server_deadline
        try:
            await self.app(scope, receive, wrapped_send)
        finally:
            state["done"] = True
            info.abandoned = _client_gone(scope) and not state.get("complete")
            app_done.set()
            tasks: list[Any] = [state["task"], deadline_task]
            for task in tasks:
                if task is None:
                    continue
                # a deadline answer already under way is let finish, not cut short
                if not (task is deadline_task and state["swallow"]):
                    task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task


def _client_gone(scope) -> bool:
    gone = scope.get(DISCONNECT_KEY)
    return gone is not None and gone.is_set()


# ── keep_alive ──────────────────────────────────────────────────────────

_DURATION = re.compile(r"^(-?\d+(?:\.\d+)?)(ms|s|m|h|d)?$")
_UNIT_S = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def parse_keep_alive(value: Any) -> float | None:
    """Ollama-style keep_alive to seconds: ``None`` = server default, ``inf`` = keep
    loaded (any negative value), ``0`` = free the model when idle. Accepts numbers
    (seconds) and duration strings such as "5m", "30s", "1h", "-1"."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(
            "keep_alive must be a number of seconds or a duration like '5m'"
        )
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        m = _DURATION.match(str(value).strip().lower())
        if not m:
            raise ValueError(
                f"invalid keep_alive {value!r}: use seconds (300), a duration ('5m', '1h'), "
                "-1 to keep the model loaded, or 0 to free it when idle"
            )
        seconds = float(m.group(1)) * _UNIT_S[m.group(2) or "s"]
    return float("inf") if seconds < 0 else seconds


def apply_keep_alive(
    registry: EngineRegistry, model: str, value: Any, request: Any
) -> None:
    """Record a request's keep_alive on its model (multi-model mode; a single-model
    server never frees its model). Unknown models are left to the request's own 404.

    Keeping a model loaded or freeing it is loading and unloading it: a caller who may not do that (not an admin)
    has its keep_alive ignored, and the server's own default applies. The request itself is served."""
    if value is None:
        return
    from fastapi import HTTPException

    try:
        seconds = parse_keep_alive(value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    from .auth_guard import is_admin

    manager = registry.model_manager
    if manager is not None and is_admin(request):
        manager.set_keep_alive(model, seconds)
    else:
        mark_ignored("keep_alive")
