"""Canonical events -> OpenAI legacy Completions (``/v1/completions``): stream chunks (as dicts), the
non-stream body as their fold, and the logprob shapes of this protocol.

``CompletionsEncoder`` owns one choice (echo, text_offset, finish); the router serialises each dict with
``to_sse``. ``CompletionBody`` accumulates a choice's chunks into the ``text_completion`` choice and
``completion_body`` assembles the response; the stream and the non-stream body share every byte of wording.
"""

from __future__ import annotations

import contextlib
import json
import time
from typing import Any

from ...usage_shapes import openai_usage
from ...x_yunshu import stamp_event
from ..events import Event, OutputState
from .chat import normalize_finish_reason


def text_chunk(
    completion_id: str,
    model: str,
    text: str,
    *,
    finish_reason: str | None = None,
    logprobs: dict | None = None,
    choice_index: int = 0,
    created: int | None = None,
) -> dict:
    """One ``text_completion`` chunk (choices[].text, not choices[].delta)."""
    choice: dict[str, Any] = {
        "index": choice_index,
        "text": text,
        "finish_reason": finish_reason,
    }
    if logprobs:
        choice["logprobs"] = logprobs
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": int(time.time()) if created is None else created,
        "model": model,
        "choices": [choice],
    }


def usage_chunk(
    completion_id: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    reasoning_tokens: int = 0,
    cached_tokens: int = 0,
    *,
    created: int | None = None,
) -> dict:
    """The final usage chunk (stream_options.include_usage). ``completion_tokens`` already includes
    reasoning; ``reasoning_tokens`` is the detail subset (OpenAI semantics)."""
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": int(time.time()) if created is None else created,
        "model": model,
        "choices": [],
        "usage": openai_usage(
            prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens
        ),
    }


def to_sse(chunk: dict) -> str:
    stamp_event(chunk)
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


def format_prompt_logprob_entries(
    prompt_lp, tokenizer, top_logprobs: int, prompt: str
) -> list[dict]:
    """Prompt-token logprob formatter for echo=true (the echo chunk's logprobs; the non-stream
    body is the fold of that chunk, so the prepend + BOS-collapse logic lives in ONE place).

    `prompt_lp` is the engine's list aligned to input_ids:
    [None, {token_id, logprob, top_logprobs?}, ...] (see _compute_prompt_logprobs_sync).
    Returns a list of {token, logprob, top_logprobs} entries aligned to the USER prompt tokens
    (the leading BOS slot collapsed for Llama/Gemma/Mistral; the first prompt token's logprob
    is null — no preceding context). Empty list when prompt_lp is not a usable list. The caller
    computes text_offset by walking token lengths.
    """
    if not (
        isinstance(prompt_lp, (list, tuple))
        and len(prompt_lp) >= 1
        and tokenizer is not None
    ):
        return []
    _tail = []
    for _e in prompt_lp[1:]:
        _tid = _e.get("token_id") if isinstance(_e, dict) else None
        try:
            _tail.append(tokenizer.decode([_tid]) if _tid is not None else "")
        except Exception:
            _tail.append("")
    _head = prompt[: max(0, len(prompt) - sum(len(s) for s in _tail))]
    # When _head=="" the tail tokens already cover the whole prompt → position 0 contributed
    # no visible text → it is a prepended BOS (Llama/Gemma/Mistral). Collapse it: list only the
    # real tokens and null the first real token's logprob. No-BOS models (Qwen) keep
    # _head=first token, so this branch is skipped and behaviour is unchanged.
    _bos_collapse = (
        _head == "" and len(prompt_lp) >= 2 and not isinstance(prompt_lp[0], dict)
    )
    if _bos_collapse:
        _src = list(prompt_lp[1:])
        _ptoks = list(_tail)
    else:
        _src = list(prompt_lp)
        _ptoks = [_head] + _tail
    _out: list[dict] = []
    for _i, _e in enumerate(_src):
        _tok = _ptoks[_i] if _i < len(_ptoks) else ""
        if isinstance(_e, dict) and not (_bos_collapse and _i == 0):
            _lpv = _e.get("logprob", 0.0)
            _top = {}
            for _t in (
                (_e.get("top_logprobs") or [])[:top_logprobs] if top_logprobs else []
            ):
                _ttid = _t.get("token_id")
                if _ttid is not None:
                    with contextlib.suppress(Exception):
                        _top[tokenizer.decode([_ttid])] = _t.get("logprob", 0.0)
        else:
            _lpv = None  # first prompt token (or BOS slot): no preceding context → null
            _top = {}
        _out.append({"token": _tok, "logprob": _lpv, "top_logprobs": _top})
    return _out


def format_streaming_logprobs(
    logprobs_list: list[dict],
    *,
    text_offset_start: int = 0,
    top_logprobs: int | None = None,
    tokenizer: Any | None = None,
) -> tuple[dict | None, int]:
    """Format per-token logprobs from streaming GenerationOutput into OpenAI Completions format.

    In streaming mode, each GenerationOutput has at most 1 logprob entry.
    Returns (logprobs_dict, new_text_offset) where new_text_offset is the
    running offset to pass into the next call.

    Per the OpenAI Completions API, logprobs must include ``text_offset``
    (character offset of each token in the output text).

    OpenAI Completions top_logprobs format: Dict[str, float] per token,
    NOT the Chat Completions style with token/logprob/bytes keys.
    """
    if not isinstance(logprobs_list, (list, tuple)) or len(logprobs_list) == 0:
        return None, text_offset_start
    entries = []
    offsets = []
    _offset = text_offset_start
    # When top_logprobs is not specified, include all available top logprobs.
    # Use a large default to avoid truncation (engine already limits this).
    _max_top = top_logprobs if top_logprobs is not None else 999
    for lp_entry in logprobs_list:
        if not isinstance(lp_entry, dict):
            continue
        token_str = lp_entry.get("token", "")
        if not token_str and "token_id" in lp_entry:
            if tokenizer is not None:
                try:
                    token_str = tokenizer.decode([lp_entry["token_id"]])
                except Exception:
                    token_str = str(lp_entry["token_id"])
            else:
                token_str = str(lp_entry["token_id"])
        top_lps = lp_entry.get("top_logprobs", [])
        # OpenAI Completions API: top_logprobs is Dict[str, float]
        decoded_top = {}
        for tlp in top_lps[:_max_top]:
            if not isinstance(tlp, dict):
                continue
            tlp_token = tlp.get("token", "")
            if not tlp_token and "token_id" in tlp:
                if tokenizer is not None:
                    try:
                        tlp_token = tokenizer.decode([tlp["token_id"]])
                    except Exception:
                        tlp_token = str(tlp["token_id"])
                else:
                    tlp_token = str(tlp["token_id"])
            if tlp_token:
                decoded_top[tlp_token] = tlp.get("logprob", 0.0)
        entries.append(
            {
                "token": token_str,
                "logprob": lp_entry.get("logprob", 0.0),
                "top_logprobs": decoded_top,
            }
        )
        offsets.append(_offset)
        _offset += len(token_str)
    if not entries:
        return None, text_offset_start
    return {
        "tokens": [e["token"] for e in entries],
        "token_logprobs": [e["logprob"] for e in entries],
        "top_logprobs": [e["top_logprobs"] for e in entries],
        "text_offset": offsets,
    }, _offset


def echo_logprobs(entries: list[dict]) -> dict | None:
    """The echoed prompt's logprobs object (offsets walk the token strings from 0)."""
    if not entries:
        return None
    offset = 0
    offsets = []
    for ent in entries:
        offsets.append(offset)
        offset += len(ent["token"])
    return {
        "tokens": [e["token"] for e in entries],
        "token_logprobs": [e["logprob"] for e in entries],
        "top_logprobs": [e["top_logprobs"] for e in entries],
        "text_offset": offsets,
    }


class CompletionsEncoder:
    """Stateful encoder of one completion choice: pipeline events -> ``text_completion`` chunk dicts.

    ``opening()`` (the echoed prompt when no prompt logprobs are asked for), ``feed`` per event (the echo
    chunk with its prompt-token logprobs rides on the ``start`` event), ``finish`` (the finish chunk).
    ``logprobs`` is the alternatives count of the protocol (0 = off); ``top_logprobs`` caps them;
    ``echo_prompt_logprobs`` (echo with logprobs asked for) puts the prompt tokens' logprobs on the echo chunk.
    """

    def __init__(
        self,
        *,
        completion_id: str,
        model: str,
        prompt: str,
        echo: bool = False,
        logprobs: int = 0,
        top_logprobs: int | None = None,
        echo_prompt_logprobs: bool = False,
        tokenizer: Any = None,
        choice_index: int = 0,
    ):
        self.completion_id = completion_id
        self.model = model
        self.prompt = prompt
        self.index = choice_index
        self._logprobs = logprobs
        self._top = top_logprobs if top_logprobs is not None else logprobs
        self._tok = tokenizer
        # the completion's text offsets continue after the echoed prompt
        self._offset = len(prompt) if echo else 0
        self._echo = echo
        self._echo_wants_lp = bool(echo and echo_prompt_logprobs)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.cached_tokens = 0

    @property
    def echo_wants_logprobs(self) -> bool:
        return self._echo_wants_lp

    def sync(self, st: OutputState) -> None:
        counts = st.counts()
        self.prompt_tokens = counts.prompt or self.prompt_tokens
        self.completion_tokens = counts.completion
        self.reasoning_tokens = max(self.reasoning_tokens, counts.reasoning)
        self.cached_tokens = max(self.cached_tokens, counts.cached)

    def _chunk(self, text: str, **kw: Any) -> dict:
        return text_chunk(
            self.completion_id, self.model, text, choice_index=self.index, **kw
        )

    def opening(self) -> list[dict]:
        if self._echo and not self._echo_wants_lp:
            return [self._chunk(self.prompt)]
        return []

    def feed(self, ev: Event, state: OutputState | None = None) -> list[dict]:
        if ev.kind == "start":
            if not self._echo_wants_lp:
                return []
            lp = None
            with contextlib.suppress(Exception):
                lp = echo_logprobs(
                    format_prompt_logprob_entries(
                        ev.output.prompt_logprobs, self._tok, self._top, self.prompt
                    )
                )
            return [self._chunk(self.prompt, logprobs=lp)]
        # reasoning-state tokens are ordinary completion text on this legacy surface
        lp = None
        if self._logprobs and ev.output is not None:
            lp, self._offset = format_streaming_logprobs(
                ev.logprobs,
                text_offset_start=self._offset,
                top_logprobs=self._top,
                tokenizer=self._tok,
            )
        return [self._chunk(ev.text, finish_reason=None, logprobs=lp)]

    def finish(self, state: OutputState) -> list[dict]:
        self.sync(state)
        return [
            self._chunk("", finish_reason=normalize_finish_reason(state.finish_reason))
        ]


class CompletionBody:
    """The non-stream body of one choice: its chunk stream folded.

    ``add`` every chunk the :class:`CompletionsEncoder` produced; ``choice()`` is the ``text_completion``
    choice. ``prompt_len`` (the echoed prompt's characters) splits the echoed prompt tokens from the
    completion tokens, which best_of ranks on.
    """

    def __init__(self, *, index: int = 0, prompt_len: int = 0):
        self.index = index
        self.prompt_len = prompt_len
        self.text = ""
        self.finish_reason: str | None = None
        self.prompt_logprobs: Any = None
        self.usage: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._lp: dict[str, list] | None = None

    def add(self, chunk: dict) -> None:
        for ch in chunk.get("choices") or []:
            self.text += ch.get("text") or ""
            lp = ch.get("logprobs")
            if lp:
                if self._lp is None:
                    self._lp = {k: [] for k in lp}
                for k, v in lp.items():
                    self._lp.setdefault(k, []).extend(v)
            if ch.get("finish_reason"):
                self.finish_reason = ch["finish_reason"]

    @property
    def logprobs(self) -> dict | None:
        return self._lp

    def drop_logprobs(self) -> None:
        self._lp = None

    def average_logprob(self) -> float:
        """Mean token logprob of the COMPLETION (the echoed prompt's tokens are the same in every
        candidate and would dilute longer completions); -inf when there are none."""
        lp = self._lp
        if not lp or "token_logprobs" not in lp:
            return float("-inf")
        probs = lp["token_logprobs"]
        offs = lp.get("text_offset")
        if self.prompt_len and isinstance(offs, list) and len(offs) == len(probs):
            probs = [
                p for p, o in zip(probs, offs, strict=True) if o >= self.prompt_len
            ]
        valid = [p for p in probs if p is not None]
        return sum(valid) / len(valid) if valid else float("-inf")

    def choice(self, index: int | None = None, *, prompt_logprobs: Any = None) -> dict:
        out: dict[str, Any] = {
            "index": self.index if index is None else index,
            "text": self.text,
            "finish_reason": self.finish_reason or "stop",
        }
        if self._lp:
            out["logprobs"] = self._lp
        if prompt_logprobs is not None:
            out["prompt_logprobs"] = prompt_logprobs
        return out


def completion_body(
    completion_id: str,
    model: str,
    choices: list[dict],
    usage: dict,
    *,
    created: int | None = None,
) -> dict:
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": int(time.time()) if created is None else created,
        "model": model,
        "choices": choices,
        "usage": usage,
    }
