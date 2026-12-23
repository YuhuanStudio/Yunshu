"""Canonical events -> OpenAI Chat Completions: stream chunks (as dicts) and the logprob / finish-reason shapes.

``ChatEncoder`` owns the state of one streamed choice (first-chunk role, tool-call index, the usage
the engine reported); the router serialises each returned dict with ``to_sse``. Everything that
words a chat response lives here so the other dialects built on chat (Ollama, Gemini) and the
Responses encoder share one definition.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable
from typing import Any

from yunshu_engine import settings
from yunshu_engine.tool_format import TRUNCATED_REASONS

from ... import reasoning_echo
from ...usage_shapes import openai_usage
from ...x_yunshu import stamp_event
from ..events import Event, OutputState


def lp_bytes(entry: dict, decoded: str, tokenizer) -> list[int]:
    """The OpenAI logprobs `bytes` field must be the token's RAW UTF-8 bytes
    so clients can reassemble a multi-byte char (CJK/emoji) that byte-level BPE split
    across tokens. `decoded.encode("utf-8")` is WRONG for a split fragment (decode() of a
    lone fragment is U+FFFD → its bytes are the replacement char, losing the real bytes).
    Prefer the engine-provided raw bytes; else recover from the token id; else fall back
    to the decoded string (correct for whole, non-split tokens)."""
    b = entry.get("bytes")
    if isinstance(b, list):
        return b
    if tokenizer is not None and "token_id" in entry:
        try:
            from yunshu_engine.text_utils import token_id_to_bytes

            return token_id_to_bytes(tokenizer, entry["token_id"], decoded)
        except Exception:
            pass
    return list(decoded.encode("utf-8")) if decoded else []


def normalize_finish_reason(reason: str | None) -> str:
    """Normalize engine finish_reason to OpenAI-compatible values.

    The engine may produce internal finish reasons (abort, cancel, error,
    timeout, memory_limit) that are not valid OpenAI finish reasons.
    Map them to the closest OpenAI equivalent.
    """
    if not reason:
        return "stop"
    # Valid OpenAI finish reasons — pass through
    if reason in ("stop", "length", "tool_calls", "content_filter"):
        return reason
    # Internal reasons → OpenAI equivalents
    _INTERNAL_MAP = {
        "abort": "stop",
        "cancel": "stop",
        "error": "stop",
        # A timeout truncated the output mid-generation, so signal it as
        # "length" (a valid OpenAI value meaning "cut short") rather than "stop" — the
        # latter is indistinguishable from natural completion, so clients (and eval
        # harnesses) couldn't tell a timed-out partial response from a finished one.
        # Consistent with memory_limit/memory_exceeded, which already map to "length".
        "timeout": "length",
        "memory_limit": "length",
        "memory_exceeded": "length",
    }
    return _INTERNAL_MAP.get(reason, "stop")


def format_chat_logprobs(
    logprobs_list: list[dict] | None,
    tokenizer=None,
    top_logprobs: int | None = None,
) -> dict | None:
    """Format per-token logprobs from GenerationOutput into OpenAI Chat format.

    Args:
        logprobs_list: Raw logprobs from engine output.
        tokenizer: Tokenizer for decoding token IDs.
        top_logprobs: Maximum number of top logprobs to return per token.
            When None, all available top logprobs are included (no truncation).
            When 0, top_logprobs are omitted entirely from the output.
    """
    # Type/length guard (not truthiness): a raw mx.array would raise on `not x`.
    if not isinstance(logprobs_list, (list, tuple)) or len(logprobs_list) == 0:
        return None
    content = []
    for lp_entry in logprobs_list:
        if not isinstance(lp_entry, dict):
            continue
        token_str = lp_entry.get("token", "")
        if not token_str and tokenizer and "token_id" in lp_entry:
            try:
                token_str = tokenizer.decode([lp_entry["token_id"]])
            except Exception:
                token_str = str(lp_entry["token_id"])
        raw_top = lp_entry.get("top_logprobs", [])
        # Apply truncation consistent with format_logprobs (non-streaming path)
        if top_logprobs is not None and top_logprobs > 0:
            raw_top = raw_top[:top_logprobs]
        decoded_top = []
        for tlp in raw_top:
            if not math.isfinite(tlp.get("logprob", 0.0)):
                continue
            tlp_token = tlp.get("token", "")
            if not tlp_token and tokenizer and "token_id" in tlp:
                try:
                    tlp_token = tokenizer.decode([tlp["token_id"]])
                except Exception:
                    tlp_token = str(tlp["token_id"])
            decoded_top.append(
                {
                    "token": tlp_token,
                    "logprob": tlp.get("logprob", 0.0),
                    "bytes": lp_bytes(tlp, tlp_token, tokenizer),
                }
            )
        content.append(
            {
                **(
                    {"token_id": lp_entry["token_id"]}
                    if settings.get_bool("YUNSHU_REPLAY_TOKEN_IDS")
                    and "token_id" in lp_entry
                    else {}
                ),
                "token": token_str,
                "logprob": lp_entry.get("logprob", 0.0),
                "bytes": lp_bytes(lp_entry, token_str, tokenizer),
                "top_logprobs": decoded_top,
            }
        )
    return {"content": content} if content else None


# ---- chunk builders (dicts; ``to_sse`` serialises) -----------------------------------------------
def to_sse(chunk: dict) -> str:
    stamp_event(chunk)
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


def _envelope(completion_id: str, model: str, choices: list, **extra: Any) -> dict:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": choices,
        **extra,
    }


def choice_chunk(
    completion_id: str,
    model: str,
    delta_content: str,
    finish_reason: str | None = None,
    thinking_content: str | None = None,
    tool_calls: list[dict] | None = None,
    logprobs: dict | None = None,
    include_role: bool = False,
    choice_index: int = 0,
) -> dict:
    """One ``chat.completion.chunk`` with a delta (the first carries ``role``; its empty content is null)."""
    if include_role and not delta_content:
        delta: dict[str, Any] = {"content": None}
    else:
        delta = {"content": delta_content}
    if include_role:
        delta["role"] = "assistant"
    if thinking_content:
        delta["reasoning_content"] = thinking_content
    if tool_calls:
        delta["tool_calls"] = tool_calls
    choice: dict[str, Any] = {
        "index": choice_index,
        "delta": delta,
        "finish_reason": finish_reason,
    }
    if logprobs:
        choice["logprobs"] = logprobs
    return _envelope(completion_id, model, [choice])


def usage_chunk(
    completion_id: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    reasoning_tokens: int = 0,
    cached_tokens: int = 0,
) -> dict:
    """The final ``include_usage`` chunk: empty choices, usage at the top level. ``completion_tokens``
    already includes reasoning (``reasoning_tokens`` is the detail subset)."""
    return _envelope(
        completion_id,
        model,
        [],
        usage=openai_usage(
            prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens
        ),
    )


def tool_start_chunk(
    completion_id: str,
    model: str,
    tc_index: int,
    tc_id: str,
    tc_name: str,
    choice_index: int = 0,
    include_role: bool = False,
) -> dict:
    """First chunk of a tool call: id + name, empty arguments (OpenAI streaming shape)."""
    delta: dict[str, Any] = {}
    if include_role:
        delta["role"] = "assistant"
    delta["content"] = None
    delta["tool_calls"] = [
        {
            "index": tc_index,
            "id": tc_id,
            "type": "function",
            "function": {"name": tc_name, "arguments": ""},
        }
    ]
    return _envelope(
        completion_id,
        model,
        [{"index": choice_index, "delta": delta, "finish_reason": None}],
    )


def tool_args_chunk(
    completion_id: str,
    model: str,
    tc_index: int,
    args_delta: str,
    choice_index: int = 0,
) -> dict:
    """Later chunk of a tool call: only the new ``function.arguments`` fragment."""
    delta: dict[str, Any] = {
        "content": None,
        "tool_calls": [{"index": tc_index, "function": {"arguments": args_delta}}],
    }
    return _envelope(
        completion_id,
        model,
        [{"index": choice_index, "delta": delta, "finish_reason": None}],
    )


def final_finish(state: OutputState, has_tool_calls: bool) -> str:
    """The finish reason chat reports for a finished stream. A truncated one is ``length`` even
    with complete tool calls in it."""
    truncated = state.finish_reason in TRUNCATED_REASONS and not state.matched_stop
    if truncated or state.call_cut:
        return "length"
    return (
        "tool_calls" if has_tool_calls else normalize_finish_reason(state.finish_reason)
    )


class ChatEncoder:
    """Stateful encoder of one chat-completion choice: pipeline events -> ``chat.completion.chunk`` dicts.

    ``feed`` per event, then ``finish`` (finish chunk, and the usage chunk when ``include_usage``). The
    totals the stream reported (``prompt_tokens`` ... ) stay readable for metrics. ``prompt_fallback``
    estimates the prompt when the engine reported none; ``tokenizer`` / ``top_logprobs`` shape logprobs.
    """

    def __init__(
        self,
        *,
        completion_id: str,
        model: str,
        include_usage: bool = False,
        want_logprobs: bool = False,
        top_logprobs: int | None = None,
        tokenizer: Any = None,
        prompt_fallback: Callable[[], int] | None = None,
        choice_index: int = 0,
    ):
        self.completion_id = completion_id
        self.model = model
        self.include_usage = include_usage
        self._want_lp = want_logprobs
        self._top = top_logprobs
        self._tok = tokenizer
        self.tokenizer = tokenizer
        self._prompt_fallback = prompt_fallback
        self.index = choice_index
        self.first_chunk = True
        self.tool_index = 0
        self.has_tool_calls = False
        self._args_streamed = False
        self._start_emitted = False
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0

    def sync(self, st: OutputState) -> None:
        """Remember the engine's running totals (called on every engine output)."""
        self.prompt_tokens = st.prompt_tokens or self.prompt_tokens
        self.completion_tokens = st.completion_tokens
        self.reasoning_tokens = st.reasoning_tokens or self.reasoning_tokens

    def _chunk(self, **kw: Any) -> dict:
        kw.setdefault("include_role", self.first_chunk)
        out = choice_chunk(
            self.completion_id, self.model, choice_index=self.index, **kw
        )
        self.first_chunk = False
        return out

    def _tool_chunks(self, ev: Event) -> list[dict]:
        out: list[dict] = []
        cid, model, idx = self.completion_id, self.model, self.index
        if ev.kind == "text":
            out.append(self._chunk(delta_content=ev.text))
        elif ev.kind == "tool_start":
            if (
                self._start_emitted
            ):  # the one before was never completed: it keeps its index
                self.tool_index += 1
                self._start_emitted = False
            out.append(
                tool_start_chunk(
                    cid,
                    model,
                    self.tool_index,
                    ev.tool.id,
                    ev.tool.name,
                    choice_index=idx,
                    include_role=self.first_chunk,
                )
            )
            self.first_chunk = False
            self._args_streamed = False
            self._start_emitted = True
        elif ev.kind == "tool_args":
            out.append(
                tool_args_chunk(cid, model, self.tool_index, ev.text, choice_index=idx)
            )
            self._args_streamed = True
        elif ev.kind == "tool_call":
            if not self._start_emitted:
                # a single-shot call (GLM: the name is bare text, so the streamer never emits a
                # start): the client keys the first delta of a tool-call index on id + name
                out.append(
                    tool_start_chunk(
                        cid,
                        model,
                        self.tool_index,
                        ev.tool.id,
                        ev.tool.name,
                        choice_index=idx,
                        include_role=self.first_chunk,
                    )
                )
                self.first_chunk = False
            if not self._args_streamed:
                args = (ev.tool.arguments or "").strip()
                if args:
                    out.append(
                        tool_args_chunk(
                            cid, model, self.tool_index, args, choice_index=idx
                        )
                    )
            self.has_tool_calls = True
            self.tool_index += 1
            self._args_streamed = False
            self._start_emitted = False
        return out

    @property
    def top_logprobs_limit(self) -> int | None:
        return self._top

    def feed(self, ev: Event, state: OutputState | None = None) -> list[dict]:
        if ev.kind == "tool_call" and state is not None:
            reasoning_echo.remember(ev.tool.id, state.thinking)
        if ev.kind in ("start", "token"):
            return []
        if ev.kind == "logprobs":
            return [
                self._chunk(
                    delta_content="",
                    logprobs=format_chat_logprobs(
                        ev.logprobs, tokenizer=self._tok, top_logprobs=self._top
                    ),
                )
            ]
        if ev.kind.startswith("tool_") or ev.via_tool:
            return self._tool_chunks(ev)
        chunk_lp = (
            format_chat_logprobs(
                ev.logprobs, tokenizer=self._tok, top_logprobs=self._top
            )
            if self._want_lp and ev.logprobs
            else None
        )
        if not (ev.text or not ev.final or chunk_lp):
            return []
        if ev.kind == "reasoning":
            return [
                self._chunk(
                    delta_content="",
                    thinking_content=ev.text,
                    finish_reason=None,
                    logprobs=chunk_lp,
                )
            ]
        return [
            self._chunk(delta_content=ev.text, finish_reason=None, logprobs=chunk_lp)
        ]

    def finish(self, state: OutputState) -> list[dict]:
        """The finish chunk, then the usage chunk (``include_usage``)."""
        self.sync(state)
        out = [
            self._chunk(
                delta_content="",
                finish_reason=final_finish(state, self.has_tool_calls),
            )
        ]
        if self.include_usage:
            out.append(self.usage(state))
        return out

    def usage_numbers(self, state: OutputState) -> tuple[int, int, int, int]:
        prompt = self.prompt_tokens
        if not prompt and self._prompt_fallback is not None:
            prompt = self._prompt_fallback()
            self.prompt_tokens = prompt
        return (
            prompt,
            self.completion_tokens,
            self.reasoning_tokens,
            state.cached_tokens,
        )

    def usage(self, state: OutputState) -> dict:
        p, c, r, k = self.usage_numbers(state)
        return usage_chunk(self.completion_id, self.model, p, c, r, k)


class ChatBody:
    """The non-stream body of one choice: its chunk stream folded (what an SDK's stream accumulator does).

    ``add`` every chunk the :class:`ChatEncoder` produced for the choice; ``choice()`` is the
    ``chat.completion`` choice (message, finish reason, logprobs when requested)."""

    def __init__(self, *, index: int = 0, want_logprobs: bool = False):
        self.index = index
        self._want_lp = want_logprobs
        self.content = ""
        self.reasoning = ""
        self.finish_reason: str | None = None
        self.prompt_logprobs: Any = None
        self.usage: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._calls: dict[int, dict[str, Any]] = {}
        self._lp: list[Any] = []

    def add(self, chunk: dict) -> None:
        for ch in chunk.get("choices") or []:
            delta = ch.get("delta") or {}
            self.content += delta.get("content") or ""
            self.reasoning += delta.get("reasoning_content") or ""
            for tc in delta.get("tool_calls") or []:
                call = self._calls.setdefault(
                    tc["index"], {"id": "", "name": "", "arguments": ""}
                )
                call["id"] = tc.get("id") or call["id"]
                fn = tc.get("function") or {}
                call["name"] = fn.get("name") or call["name"]
                call["arguments"] += fn.get("arguments") or ""
            lp = ch.get("logprobs")
            if lp:
                self._lp.extend(lp.get("content") or [])
            if ch.get("finish_reason"):
                self.finish_reason = ch["finish_reason"]

    @property
    def tool_calls(self) -> list[dict]:
        return [
            {
                "id": c["id"],
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"]},
            }
            for _, c in sorted(self._calls.items())
        ]

    def choice(self) -> dict:
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.reasoning:
            message["reasoning_content"] = self.reasoning
        calls = self.tool_calls
        if calls:
            message["tool_calls"] = calls
        out: dict[str, Any] = {
            "index": self.index,
            "message": message,
            "finish_reason": self.finish_reason or "stop",
        }
        if self._want_lp:
            out["logprobs"] = {"content": self._lp} if self._lp else None
        if self.prompt_logprobs is not None:
            out["prompt_logprobs"] = self.prompt_logprobs
        return out


def merge_choice_usage(
    usages: Iterable[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """(prompt, completion, reasoning, cached) of n choices: the prompt and cache hit once, completions summed."""
    us = list(usages)
    return (
        max(u[0] for u in us),
        sum(u[1] for u in us),
        sum(u[2] for u in us),
        max(u[3] for u in us),
    )


def usage_numbers_of(usage: dict) -> tuple[int, int, int, int]:
    """(prompt, completion, reasoning, cached) read back from an OpenAI ``usage`` object."""
    return (
        usage.get("prompt_tokens", 0),
        usage.get("completion_tokens", 0),
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
    )


def chat_body(
    completion_id: str,
    model: str,
    bodies: list[ChatBody],
    *,
    created: int | None = None,
) -> dict:
    """The ``chat.completion`` object of the folded choices (usage: the prompt once, completions summed)."""
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()) if created is None else created,
        "model": model,
        "choices": [b.choice() for b in bodies],
        "usage": openai_usage(*merge_choice_usage(b.usage for b in bodies)),
    }
