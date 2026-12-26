"""Orphan adoption: a generation whose client vanished is kept for a short window.

Agent clients (Claude Code, Codex) give up on a long streamed reply after their own
timeout and re-send the identical request (often non-streaming). Cancelling at
disconnect throws away minutes of decoding that the retry then repeats from scratch.
Here the generation keeps running into a buffer for ``YUNSHU_ORPHAN_GRACE_SECONDS``;
an identical request arriving inside the window is attached to it (buffered tokens
replay at once, the rest follow live). At the window's end nothing adopted it, so it
is cancelled. Two LIVE identical requests are never merged: only an orphan is adopted.

Everything here runs on the event loop; the engine's executor threads only touch
``real_cancel`` (a threading.Event the runner already polls).
"""

from __future__ import annotations

import array
import asyncio
import contextlib
import copy
import hashlib
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

logger = logging.getLogger(__name__)
# what the gateway puts on a request's cancel event and the engines read from the one they are handed
FORWARDED_CANCEL_ATTRS = (
    "work",
    "subagent",
    "client_request_id",
    "cache_store",
    "client_echoes_reasoning",
)

# Request fields that do not change what is generated.
_VOLATILE = frozenset(
    {
        "cancel_event",
        "timeout_seconds",
        "timeout",
        "prompt_cache_key",
        "prompt_cache_retention",
        "prompt_cache_options",
        "prompt_cache_plan",
        "user",
        "metadata",
        "request_id",
        "stream",
        "stream_options",
    }
)


class AutoSeed(int):
    """A seed the server made up (the caller gave none): not part of a request's identity."""


# What a field means when a request omits it (the engine's defaults), so a stream and a
# non-streaming request that spell the same thing differently still match.
_DEFAULTS: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "xtc_probability": 0.0,
    "xtc_threshold": 0.0,
    "typical_p": 1.0,
    "mirostat": 0,
    "dry_multiplier": 0.0,
    "logprobs": False,
    "top_logprobs": None,
    "stop": None,
    "stop_token_ids": None,
    "enable_thinking": None,
}


def _normalize(params: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sorted(params.items()):
        if k in _VOLATILE:
            continue
        if k == "seed" and (v is None or isinstance(v, AutoSeed)):
            v = "auto"
        if k in _DEFAULTS and (
            v == _DEFAULTS[k] or (v in ([], ()) and _DEFAULTS[k] is None)
        ):
            continue
        out[k] = v
    out.setdefault("seed", "auto")
    return out


def key_parts(model: str, messages: Any, params: dict[str, Any]) -> dict[str, str]:
    """Short hash per request field, to log which field made two requests differ."""
    out = {"model": model, "messages": messages, **_normalize(params)}
    return {
        k: hashlib.sha1(
            json.dumps(v, sort_keys=True, default=repr).encode()
        ).hexdigest()[:6]
        for k, v in out.items()
    }


def request_key(model: str, messages: Any, params: dict[str, Any]) -> str | None:
    """Stable identity of a generation request, or None when it cannot be keyed
    (an object without a stable JSON form, such as a callable): no adoption then."""
    body = {"model": model, "messages": messages, "params": _normalize(params)}
    try:
        text = json.dumps(body, sort_keys=True, default=_unstable)
    except _UnkeyableError:
        return None
    return hashlib.sha256(text.encode()).hexdigest()


def history_of(model: str, messages: Any, *owner: Any) -> list[str]:
    """A conversation as comparable parts: whose it is (the model and ``owner``: API key, adapter, cache salt),
    then one string per message. Only requests of the same owner are the same conversation."""
    return [
        json.dumps([model, *owner], default=repr),
        *(json.dumps(m, sort_keys=True, default=repr) for m in messages or []),
    ]


def superseded(old: list[str], new: list[str]) -> bool:
    """Whether ``new`` shows the client of ``old`` has moved on, so the reply to ``old`` will not be asked for again:
    ``new`` goes on past the whole of ``old``, or replaces the last message of a conversation that already had a
    reply. Two requests that only share a system prompt are different conversations."""
    if len(old) < 2 or len(new) < len(old) or new == old:
        return False
    if new[: len(old)] == old:
        return True
    head = old[:-1]
    return new[: len(head)] == head and any('"role": "assistant"' in m for m in head)


class _UnkeyableError(Exception):
    pass


def _unstable(obj: Any) -> Any:
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=repr)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dataclass_fields__"):
        return {f: getattr(obj, f) for f in obj.__dataclass_fields__}
    raise _UnkeyableError(type(obj).__name__)


class _LinkedEvent(threading.Event):
    """The engine-side cancel event. The runner attaches the live ``RunStats`` to it when the
    request is admitted; the first consumer's own event gets the same object at that moment, so
    the console sees queued -> prefill -> decode from the start and not only from the first token."""

    mirror: Any = None

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "run_stats" and self.mirror is not None:
            self.mirror.run_stats = value


_LP_KEYS = frozenset(("token_id", "logprob", "top_logprobs"))
_TOP_KEYS = frozenset(("token_id", "logprob"))
_PROMPT_KEYS = frozenset(("token_id", "logprob"))


class PackedLogprob:
    """One token's logprob record as two typed arrays (ids as int64, values as double).

    A dict record with 20 top entries held about 5.5 KB per token; this holds about 0.94 KB
    (measured with probe_buffer_bytes.py, top-20 logprobs). Both
    arrays store Python ints and floats exactly, so unpacking gives back the same record.
    """

    __slots__ = ("token_id", "logprob", "top_ids", "top_lps")

    def __init__(self, token_id, logprob, top_ids, top_lps):
        self.token_id = token_id
        self.logprob = logprob
        self.top_ids = top_ids
        self.top_lps = top_lps


def _is_plain_record(lp) -> bool:
    """A token record ``{token_id, logprob[, top_logprobs]}`` with exact int/float types."""
    if type(lp) is not dict or type(lp.get("token_id")) is not int:
        return False
    if type(lp.get("logprob")) is not float:
        return False
    keys = lp.keys()
    if keys == _PROMPT_KEYS:
        return True
    if keys != _LP_KEYS or type(lp["top_logprobs"]) is not list:
        return False
    return all(
        type(e) is dict
        and e.keys() == _TOP_KEYS
        and type(e["token_id"]) is int
        and type(e["logprob"]) is float
        for e in lp["top_logprobs"]
    )


def _pack_one(lp):
    if not _is_plain_record(lp):
        return lp  # anything else is kept as it was
    if "top_logprobs" not in lp:
        return PackedLogprob(lp["token_id"], lp["logprob"], None, None)
    top = lp["top_logprobs"]
    return PackedLogprob(
        lp["token_id"],
        lp["logprob"],
        array.array("q", [e["token_id"] for e in top]),
        array.array("d", [e["logprob"] for e in top]),
    )


def _unpack_one(p):
    if type(p) is not PackedLogprob:
        return p
    if p.top_ids is None:
        return {"token_id": p.token_id, "logprob": p.logprob}
    return {
        "token_id": p.token_id,
        "logprob": p.logprob,
        "top_logprobs": [
            {"token_id": t, "logprob": v}
            for t, v in zip(p.top_ids, p.top_lps, strict=True)
        ],
    }


def _pack_list(values):
    if type(values) is list:
        return [_pack_one(x) for x in values]
    return _pack_one(values)


def _unpack_list(values):
    if type(values) is list:
        return [_unpack_one(x) for x in values]
    return _unpack_one(values)


def _has_packed(values) -> bool:
    if type(values) is list:
        return any(type(x) is PackedLogprob for x in values)
    return type(values) is PackedLogprob


def pack_output(out: Any) -> Any:
    """A copy of ``out`` whose logprob and prompt-logprob records are packed (the buffer keeps
    this copy)."""
    changed = {}
    lps = getattr(out, "logprobs", None)
    if lps:
        packed = _pack_list(lps)
        if packed is not lps and _has_packed(packed):
            changed["logprobs"] = packed
    plps = getattr(out, "prompt_logprobs", None)
    if plps:
        packed = _pack_list(plps)
        if _has_packed(packed):
            changed["prompt_logprobs"] = packed
    if not changed:
        return out
    clone = copy.copy(out)
    for name, value in changed.items():
        setattr(clone, name, value)
    return clone


def unpack_output(out: Any) -> Any:
    """The output as the engine produced it: packed records become dicts again."""
    changed = {}
    for name in ("logprobs", "prompt_logprobs"):
        values = getattr(out, name, None)
        if values and _has_packed(values):
            changed[name] = _unpack_list(values)
    if not changed:
        return out
    clone = copy.copy(out)
    for name, value in changed.items():
        setattr(clone, name, value)
    return clone


class Generation:
    """One engine generation: a pump task fills ``buffer``; consumers read by index."""

    def __init__(self, key: str, real_cancel: threading.Event):
        self.key = key
        self.real_cancel = real_cancel
        self.buffer: list[Any] = []
        self.finished = False
        self.error: BaseException | None = None
        self.attached = True
        self.created = time.monotonic()
        self.detached_at: float | None = None
        self.deadline: float | None = None
        self.changed = asyncio.Event()
        self.pump: asyncio.Task | None = None
        self.timer: asyncio.TimerHandle | None = None
        self.adopted = 0
        self.request_ids: set[str] = set()  # ids a cancel request may name this run by
        self.parts: Any = {}  # dict of field hashes, or a callable that makes it (resolved at detach)
        self.history: Any = None  # ``history_of`` its conversation, or a callable that makes it (resolved at detach)
        self.delivered = 0  # outputs the first consumer has taken AND resumed after
        self.gated = False

    def notify(self) -> None:
        ev, self.changed = self.changed, asyncio.Event()
        ev.set()

    @property
    def tokens(self) -> int:
        return (
            max((getattr(o, "completion_tokens", 0) or 0) for o in self.buffer)
            if self.buffer
            else 0
        )

    @property
    def adoptable(self) -> bool:
        """Finished-cleanly or still running; a cancelled / failed run is not."""
        if self.error is not None or self.real_cancel.is_set():
            return False
        if self.finished and self.buffer:
            last = self.buffer[-1]
            return not getattr(last, "error", None) and last.finish_reason not in (
                "cancel",
                "error",
                "timeout",
            )
        return True


class OrphanRegistry:
    """Detached generations by request key (attached ones are not adoptable)."""

    def __init__(self) -> None:
        self._orphans: dict[str, Generation] = {}
        self.adopted_total = 0
        self.expired_total = 0
        self.saved_tokens = 0

    # ── introspection ──
    def snapshot(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        return [
            {
                "key": g.key[:12],
                "tokens": g.tokens,
                "running": not g.finished,
                "orphaned_s": round(now - (g.detached_at or now), 1),
                "expires_in_s": round(max(0.0, (g.deadline or now) - now), 1),
            }
            for g in self._orphans.values()
        ]

    def stats(self) -> dict[str, Any]:
        return {
            "orphans": self.snapshot(),
            "adopted_total": self.adopted_total,
            "expired_total": self.expired_total,
            "saved_tokens": self.saved_tokens,
        }

    # ── lifecycle ──
    def take(self, key: str) -> Generation | None:
        gen = self._orphans.get(key)
        if gen is None:
            return None
        if not gen.adoptable:
            self._drop(gen, cancel=True)
            return None
        del self._orphans[key]
        if gen.timer is not None:
            gen.timer.cancel()
            gen.timer = None
        gen.attached = True
        gen.adopted += 1
        gen.detached_at = gen.deadline = None
        self.adopted_total += 1
        self.saved_tokens += gen.tokens
        return gen

    def drop_superseded(self, history: list[str]) -> None:
        """End the orphans whose conversation the request of ``history`` has moved past: their work is of no use and
        they hold a slot."""
        for gen in list(self._orphans.values()):
            if gen.history is not None and superseded(gen.history, history):
                logger.info(
                    "orphan superseded by the conversation's next request: %d tokens, %s",
                    gen.tokens,
                    "finished" if gen.finished else "still decoding",
                )
                self.expired_total += 1
                self._drop(gen, cancel=True)

    def detach(self, gen: Generation, grace: float, limit: int) -> None:
        """The consumer is gone: keep the generation for ``grace`` seconds."""
        gen.attached = False
        if grace <= 0 or not gen.adoptable:
            self._drop(gen, cancel=True)
            return
        loop = asyncio.get_running_loop()
        now = time.monotonic()
        gen.detached_at = now
        gen.deadline = now + grace
        older = self._orphans.get(gen.key)
        if older is not None and older is not gen:
            self._drop(older, cancel=True)
        self._orphans[gen.key] = gen
        gen.timer = loop.call_later(grace, self._expire, gen)
        while len(self._orphans) > max(1, limit):
            oldest = min(self._orphans.values(), key=lambda g: g.detached_at or 0.0)
            self._drop(oldest, cancel=True)
        logger.info(
            "orphan kept: %d tokens so far, %s, window %.0fs",
            gen.tokens,
            "finished" if gen.finished else "still decoding",
            grace,
        )

    def _expire(self, gen: Generation) -> None:
        if self._orphans.get(gen.key) is gen and not gen.attached:
            self.expired_total += 1
            logger.info("orphan expired unadopted: %d tokens wasted", gen.tokens)
            self._drop(gen, cancel=True)

    def _drop(self, gen: Generation, cancel: bool) -> None:
        if self._orphans.get(gen.key) is gen:
            del self._orphans[gen.key]
        if gen.timer is not None:
            gen.timer.cancel()
            gen.timer = None
        if cancel:
            gen.real_cancel.set()
        if not gen.attached:
            gen.buffer = []

    def cancel_all(self) -> None:
        for gen in list(self._orphans.values()):
            self._drop(gen, cancel=True)

    def cancel_request(self, request_id: str) -> bool:
        """An explicit cancel (Stop, the cancel endpoints) naming a parked generation: stop
        it now instead of letting it decode through the window or replay to a regenerate."""
        hit = [g for g in self._orphans.values() if request_id in g.request_ids]
        for gen in hit:
            self._drop(gen, cancel=True)
        return bool(hit)


_registry = OrphanRegistry()


def get_registry() -> OrphanRegistry:
    return _registry


async def _pump(gen: Generation, agen: AsyncIterator[Any]) -> None:
    try:
        async for out in agen:
            if not gen.attached and gen.real_cancel.is_set():
                break
            gen.buffer.append(pack_output(out))
            gen.notify()
            if not gen.gated and bool(getattr(out, "new_text", None)):
                # The engine releases its first-delivery handoff (a heap collection that
                # must not delay the first token) when we ask for the next output: hold
                # until the consumer has taken this one and resumed.
                gen.gated = True
                idx = len(gen.buffer)
                deadline = time.monotonic() + 2.0
                while (
                    gen.delivered < idx
                    and gen.attached
                    and not gen.real_cancel.is_set()
                    and time.monotonic() < deadline
                ):
                    await asyncio.sleep(0.005)
    except asyncio.CancelledError:
        raise
    except BaseException as exc:  # surfaced to whoever reads the generation
        gen.error = exc
    finally:
        gen.finished = True
        gen.notify()
        aclose = getattr(agen, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except BaseException:  # noqa: BLE001 - cleanup only
                logger.debug("orphan pump aclose failed", exc_info=True)


def _publish_stats(
    gen: Generation, caller_cancel: Any, out: Any, replay_n: int
) -> None:
    """Give the request's tracker the run statistics it reports to the console.

    The first consumer shares the engine's live ``RunStats``. An adopter gets a rebased copy:
    its clock starts at adoption and ``generated`` counts only what was decoded after it, so
    replayed tokens never read as a burst of speed or a negative TTFT (``replayed`` keeps the
    count for the per-response stats)."""
    orig = getattr(gen.real_cancel, "run_stats", None)
    if orig is None:
        return
    if replay_n < 0:
        caller_cancel.run_stats = orig
        return
    mine = getattr(caller_cancel, "run_stats", None)
    now = time.perf_counter()
    if mine is None or mine is orig:
        import dataclasses

        mine = dataclasses.replace(orig)
        # EVERY timestamp of the request comes from one clock, the adopter's. ``t_prefill_start`` is
        # the one that matters: ``prefill_began`` prefers it over ``t_admit``, so leaving the
        # original's there put ``queue_wait = t_prefill_start - t_submit`` below zero and let the
        # adopter report the orphan's whole prefill as its own (two served rows on 12-26:
        # -4587.2 ms with prefill_ms 4587.2, -542.8 ms with 542.8). The adopter prefilled nothing,
        # so its prefill is unknown, not borrowed.
        mine.t_submit = mine.t_admit = mine.t_first = mine.t_last = now
        mine.t_prefill_start = mine.t_prefill_end = now
        mine.prefill_done = mine.prefill_total
        mine.generated = 0
        mine.replayed = replay_n  # type: ignore[attr-defined]
        caller_cancel.run_stats = mine
    done = int(getattr(out, "completion_tokens", 0) or 0)
    if done > replay_n:
        mine.generated = done - replay_n
        mine.t_last = now
    if getattr(out, "finished", False):
        mine.finish_reason = getattr(out, "finish_reason", None) or "stop"


def explicitly_cancelled(cancel_event: Any) -> bool:
    """Someone asked for the cancel (the cancel endpoints, a deadline), as opposed to a
    disconnect: that must stop the work at once."""
    return bool(getattr(cancel_event, "explicit_cancel", False))


async def run(
    key: str | None,
    start: Callable[[threading.Event], AsyncIterator[Any]],
    caller_cancel: threading.Event,
    grace: float,
    limit: int,
    registry: OrphanRegistry | None = None,
    parts: dict[str, str] | Callable[[], dict[str, str]] | None = None,
    history: Callable[[], list[str]] | None = None,
) -> AsyncIterator[Any]:
    """Serve one request: adopt an orphan with ``key`` or start ``start(real_cancel)``.

    Yields the generation's outputs. If the caller goes away mid-way (its cancel event is
    set or the iterator is closed) the generation is parked for ``grace`` seconds instead
    of being cancelled.
    """
    reg = registry or _registry
    gen = reg.take(key) if (key and grace > 0) else None
    if gen is not None:
        logger.info(
            "orphan adopted: %d tokens replayed, %s",
            gen.tokens,
            "already finished" if gen.finished else "still decoding",
        )
        # who asked again can change its class, not who left
        if (work := getattr(caller_cancel, "work", None)) is not None:
            gen.real_cancel.work = work  # type: ignore[attr-defined]
    else:
        if history is not None and reg._orphans:
            reg.drop_superseded(history())
        if key and grace > 0 and reg._orphans and parts:
            # hashing every field costs as much as the key: only when a mismatch is logged
            parts = parts() if callable(parts) else parts
            for other in reg._orphans.values():
                diff = sorted(
                    k
                    for k in set(parts) | set(other.parts)
                    if parts.get(k) != other.parts.get(k)
                )
                logger.info("orphan not adopted: request differs in %s", diff)
        real_cancel = _LinkedEvent()
        real_cancel.mirror = caller_cancel
        # what the gateway put on the request's cancel event and the engines read from the one
        # they are handed: priority, ids, and the X-Yunshu-Cache-Store: off opt-out
        for attr in FORWARDED_CANCEL_ATTRS:
            if hasattr(caller_cancel, attr):
                setattr(real_cancel, attr, getattr(caller_cancel, attr))
        gen = Generation(key or "", real_cancel)
        gen.request_ids = {
            str(i)
            for i in (
                getattr(caller_cancel, "client_request_id", None),
                getattr(caller_cancel, "engine_request_id", None),
            )
            if i
        }
        gen.parts = parts or {}  # resolved at detach when given lazily
        gen.history = history
        gen.pump = asyncio.ensure_future(_pump(gen, start(real_cancel).__aiter__()))
    index = 0
    clean = False
    replay_n = gen.tokens if gen.adopted else -1  # tokens the adopter gets at once
    try:
        while True:
            if caller_cancel.is_set():
                return
            while index < len(gen.buffer):
                out = gen.buffer[index]
                index += 1
                _publish_stats(gen, caller_cancel, out, replay_n)
                yield unpack_output(out)
                gen.delivered = max(gen.delivered, index)
                if caller_cancel.is_set():
                    return
            if gen.finished and index >= len(gen.buffer):
                clean = True
                if gen.error is not None:
                    raise gen.error
                return
            waiter = gen.changed
            if index < len(gen.buffer) or gen.finished:
                continue
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(waiter.wait(), timeout=0.25)
            if caller_cancel.is_set():
                return
    finally:
        if getattr(gen.real_cancel, "mirror", None) is caller_cancel:
            setattr(gen.real_cancel, "mirror", None)  # noqa: B010 - an attribute the Event type does not declare
        gen.delivered = max(gen.delivered, index)
        if clean:
            reg._drop(gen, cancel=False)
        elif (
            explicitly_cancelled(caller_cancel)
            or not key
            or grace <= 0
            or not caller_cancel.is_set()
        ):
            # A cancel request, or the consumer simply stopped reading (a deliberate
            # break): only a disconnect, which the gateway signals on the event before
            # it closes the stream, is worth keeping.
            reg._drop(gen, cancel=True)
            caller_cancel.set()
            gen.delivered = len(gen.buffer) + 1
            if gen.pump is not None:
                # Let the engine wind the row down before this request is reported done.
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(asyncio.shield(gen.pump), timeout=30.0)
        else:
            if callable(gen.parts):
                gen.parts = gen.parts()
            if callable(gen.history):
                gen.history = gen.history()
            reg.detach(gen, grace, limit)
