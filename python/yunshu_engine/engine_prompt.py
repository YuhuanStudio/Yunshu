"""Prompt formatting for the Engine: chat-template rendering, thinking / effort template kwargs, tool
guidance, tool-call normalisation, prompt tokenisation with the template cache and EOS / suppress ids.

Moved verbatim from engine.py (ARCH s13, no behaviour change). Engine inherits PromptMixin.
"""

from __future__ import annotations

import array
import contextlib
import hashlib
import json
import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import jinja2.exceptions
import mlx.core as mx

from yunshu_common.big_text import compact

from . import (
    answer_now,
)
from .arch import registry
from .chat_profile import template_text as chat_template_text
from .context_budget import TemplateRefusalError
from .request_tracker import may_keep
from .special_tokens import neutralize_special_text
from .video_input import FrameGroup, time_marker

logger = logging.getLogger("yunshu_engine.engine")

_MEDIA_PARTS = {
    "image_url": "image",
    "video_url": "video",
    "video_file": "video",
    "input_audio": "audio",
    "audio_url": "audio",
}
# a chat template's media placeholder token (<|image_pad|>, <|vision_start|>, <|image|>, <image>, <|audio|>, [IMG])
_MEDIA_TOKEN = re.compile(
    r"<\|?[^<>\s]*(?:image|img|audio|video|vision)[^<>\s]*\|?>|\[(?:IMG|AUDIO)\]",
    re.IGNORECASE,
)


def _text_separator(content: list) -> str:
    """How the text parts of one message are joined (Chat/Responses flatten text-only blocks with newlines; cache
    markers retain the parts, and those keep that exact input text)."""
    marked = any(
        isinstance(p, dict) and p.get("prompt_cache_breakpoint") for p in content
    )
    return "\n" if marked else " "


class _VLMTextPromptCache:
    """Thread-safe LRU cache for VLM text prompt tokenization results.

    Caches the output of _format_prompt() + tokenizer.encode() keyed by a
    content hash of the input messages.  On cache hit, the expensive
    tokenization step is skipped entirely.

    Also caches the output of _processor.apply_chat_template() for the VLM
    vision path (VLM models with images/audio), keyed by messages + template
    kwargs hash.

    Memory-bounded with LRU eviction by entry count AND total size (a few long agent
    prompts must not pin hundreds of MB): token ids are kept as a compact int32 array
    (4 bytes a token, a Python list costs about 36), and the cache holds at most
    ``max_total_tokens`` tokens / ``max_total_chars`` template characters.
    Thread-safe via internal lock.
    """

    def __init__(
        self,
        max_entries: int = 256,
        max_total_tokens: int = 4_000_000,
        max_total_chars: int = 16_000_000,
    ) -> None:
        from collections import OrderedDict

        self._cache: OrderedDict[str, array.array] = OrderedDict()
        self._template_cache: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._max_total_tokens = max_total_tokens
        self._max_total_chars = max_total_chars
        self._total_tokens = 0
        self._total_chars = 0
        self._stats = {"hits": 0, "misses": 0, "evictions": 0}
        from .tokenizer_prefix import TokenizerPrefixCache

        self.prefix_tokens = TokenizerPrefixCache()

    @staticmethod
    def _compute_messages_hash(
        messages: list[dict], enable_thinking: bool | None = None
    ) -> str:
        """Stable hash of message content for cache keying. Key order is kept: a template writes a
        dict (tool arguments, a schema) in its own order, so two orders are two prompts."""
        import hashlib
        import json

        h = hashlib.blake2b(digest_size=16)
        h.update(json.dumps(compact(messages), ensure_ascii=False).encode())
        if enable_thinking is not None:
            h.update(str(enable_thinking).encode())
        return h.hexdigest()

    def get_token_ids(self, cache_key: str) -> list[int] | None:
        """Look up cached token IDs for a prompt."""
        with self._lock:
            entry = self._cache.get(cache_key)
            if entry is not None:
                self._cache.move_to_end(cache_key)
                self._stats["hits"] += 1
                return entry.tolist()
            self._stats["misses"] += 1
            return None

    def put_token_ids(self, cache_key: str, token_ids: list[int]) -> None:
        """Store token IDs for a prompt."""
        if not may_keep():
            return
        if len(token_ids) > self._max_total_tokens:
            return  # one prompt larger than the whole budget is not worth keeping
        packed = array.array("i", token_ids)
        with self._lock:
            old = self._cache.pop(cache_key, None)
            if old is not None:
                self._total_tokens -= len(old)
            while self._cache and (
                len(self._cache) >= self._max_entries
                or self._total_tokens + len(packed) > self._max_total_tokens
            ):
                _, evicted = self._cache.popitem(last=False)
                self._total_tokens -= len(evicted)
                self._stats["evictions"] += 1
            self._cache[cache_key] = packed
            self._total_tokens += len(packed)

    def get_template_text(self, cache_key: str) -> str | None:
        """Look up cached chat template text for VLM vision path."""
        with self._lock:
            entry = self._template_cache.get(cache_key)
            if entry is not None:
                self._template_cache.move_to_end(cache_key)
                self._stats["hits"] += 1
                return entry
            self._stats["misses"] += 1
            return None

    def put_template_text(self, cache_key: str, template_text: str) -> None:
        """Store chat template text for VLM vision path."""
        if not may_keep() or len(template_text) > self._max_total_chars:
            return
        with self._lock:
            old = self._template_cache.pop(cache_key, None)
            if old is not None:
                self._total_chars -= len(old)
            while self._template_cache and (
                len(self._template_cache) >= self._max_entries
                or self._total_chars + len(template_text) > self._max_total_chars
            ):
                _, evicted = self._template_cache.popitem(last=False)
                self._total_chars -= len(evicted)
                self._stats["evictions"] += 1
            self._template_cache[cache_key] = template_text
            self._total_chars += len(template_text)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._template_cache.clear()
            self._total_tokens = self._total_chars = 0
        self.prefix_tokens.clear()

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            s = dict(self._stats)
            s["tokenization_entries"] = len(self._cache)
            s["template_entries"] = len(self._template_cache)
            s["max_entries"] = self._max_entries
            s["cached_tokens"] = self._total_tokens
            s["template_chars"] = self._total_chars
            return s


class PromptMixin:
    # Provided by Engine and the other mixins (declared for the type checker only; no attribute is created here).
    _config: dict
    _tokenizer: Any
    _processor: Any
    _text_prompt_cache: Any
    _model_default_thinking: Any
    _reasoning_markers: Callable[..., Any]
    _native_video_for: Callable[..., bool]
    tokenizer: Any

    if TYPE_CHECKING:

        @property
        def model_name(self) -> str: ...

    def _default_enable_thinking(
        self, enable_thinking: bool | None, constrained: bool = False
    ) -> bool | None:
        """Gemma-4's template enables thinking by default but emits inline
        ``thought`` tokens that don't auto-stop; default it off unless the
        caller asked. Applied to streaming and non-streaming alike.

        A JSON-schema / grammar constraint masks the output from its first token,
        so a template that opens ``<think>`` would have the reasoning forced into
        the schema and the content would come back empty. Constrained requests
        therefore default to thinking off unless the caller asked for it."""
        if enable_thinking is not None:
            return enable_thinking
        if getattr(self, "_model_default_thinking", None) is not None:
            return cast("bool | None", self._model_default_thinking)
        if constrained:
            return False
        t = registry.traits(self._config.get("model_type"), self.model_name)
        if t.thinking_default is not None:
            return t.thinking_default
        return self._template_thinking_default()

    def _template_thinking_default(self) -> bool | None:
        """What the chat template does with no ``enable_thinking`` (None: it has no such switch). mlx-lm's tokenizer
        wrapper would fill the gap with True for every template that mentions <think>, which opens the block on the
        0.8B / 2B templates that stay closed unless asked."""
        from .model_card import thinking_default_on

        for name in ("_tokenizer", "_processor"):
            text = getattr(getattr(self, name, None), "chat_template", None)
            if isinstance(text, str) and "enable_thinking" in text:
                return thinking_default_on(text)
        return None

    @staticmethod
    def _raw_prompt_text(messages: list[dict], kwargs: dict) -> str | list[int] | None:
        """The text of a ``/v1/completions`` string prompt (sent as-is, no chat template),
        or None for a chat prompt."""
        if not kwargs.get("raw_prompt"):
            return None
        ids = kwargs.get("raw_prompt_ids")
        if ids is not None:
            if (
                not isinstance(ids, list)
                or not ids
                or any(type(t) is not int or t < 0 for t in ids)
            ):
                raise ValueError(
                    "prompt: token ids must be non-empty non-negative integers"
                )
            return list(ids)
        content = messages[0].get("content") if len(messages) == 1 else None
        if not isinstance(content, str):
            raise ValueError("raw_prompt needs exactly one string prompt")
        return content

    def _tool_guide(self, spec: dict | None, thinking_open: bool):
        """A ``ToolCallGuide`` for this request's tools (structural-tag constrained
        decoding), or None: no tools, auto choice (only a forced choice is constrained), or a model / tool
        set the grammar cannot cover (the reply is then decoded unconstrained)."""
        if not spec:
            return None
        from . import tool_call_grammar as tcg

        cache = self.__dict__.setdefault("_tool_grammars", {})
        key = tcg.grammar_key(spec["tools"], spec["tool_choice"], spec["parallel"])
        if key not in cache:
            cfg = self._config or {}
            vocab = (cfg.get("text_config") or {}).get("vocab_size") or cfg.get(
                "vocab_size"
            )
            tok = self._tokenizer
            vocab = int(vocab or len(getattr(tok, "_tokenizer", tok)))
            if len(cache) >= 8:
                cache.pop(next(iter(cache)))
            cache[key] = tcg.compile_tool_grammar(
                spec["tools"],
                tok,
                vocab,
                tool_choice=spec["tool_choice"],
                parallel=spec["parallel"],
                stop_ids=self._get_eos_ids(),
            )
        grammar = tcg.require_tool_grammar(cache[key], spec["tool_choice"])
        return grammar.guide(thinking_open=thinking_open) if grammar else None

    def _build_vlm_messages(
        self,
        messages: list[dict],
        max_images: int | None = None,
        frame_groups: list[FrameGroup] | None = None,
    ) -> list[dict]:
        """The messages of a request with media: what ``_template_messages_clean`` hands the text path, except that
        a message with media keeps its part list, each text part as the caller sent it and a placeholder where each
        medium stands: the model's template decides what goes between them, as with the maker's own processor.

        Args:
            max_images: If set, limits the number of image placeholders to this
                count.  This must match the actual number of image paths passed
                to the model (after single-image truncation).  Without this,
                the template would contain more image placeholders than actual
                images, causing a mismatch for the arch single_image_only_types.
        """
        # VIDEO : _extract_video_frames appends each video's frames to
        # image_paths and the caller passes max_images=len(image_paths). But this
        # builder previously emitted NO placeholder for video_url/video_file parts, so
        # placeholders < images → mlx_vlm masked_scatter crash ("tokens 0, features N").
        # The extra placeholders needed for frames = max_images − (image_url parts we
        # emit). Pre-count to derive it, then emit them at the FIRST video part (frames
        # are appended after real images, so this keeps the count exact + order sane).
        native_video = self._native_video_for(messages)
        # frames of a video the model takes as images: one image placeholder per frame, where the video part stands,
        # each with the family's own words for when that frame was in front of it (``frame_groups`` per video part in
        # order); without groups they are deferred to the end of the message
        in_place = iter(frame_groups or ())
        place_frames = frame_groups is not None
        traits = registry.traits(self._config.get("model_type"), self.model_name)
        pattern = traits.frame_time_pattern
        _num_img_parts = 0
        _has_video = False
        for _m in messages:
            _c = _m.get("content", "")
            if isinstance(_c, list):
                for _p in _c:
                    if isinstance(_p, dict):
                        if _p.get("type") == "image_url":
                            _num_img_parts += 1
                        elif _p.get("type") in ("video_url", "video_file"):
                            _has_video = True
        _emitted_img = (
            min(_num_img_parts, max_images)
            if max_images is not None
            else _num_img_parts
        )
        _video_ph_total = (
            max(0, max_images - _emitted_img)
            if (
                max_images is not None
                and _has_video
                and not native_video
                and not place_frames
            )
            else 0
        )

        vlm_messages = []
        _image_count = 0
        _video_emitted = False
        for msg in messages:
            content = msg.get("content", "")
            out = {
                "role": msg.get("role", "user"),
                "content": self._extract_text(content),
                **self._tool_fields(msg),
            }
            vlm_messages.append(out)
            if not isinstance(content, list):
                continue
            parts: list[dict] = []
            run: list[str] = []
            keep_parts = False
            _emit_video_frames_here = False

            def flush(run: list[str] = run, parts: list[dict] = parts) -> None:
                if run:
                    parts.append({"type": "text", "text": "".join(run)})
                    run.clear()

            def place(kind: str, count: int = 1, flush: Any = flush) -> None:
                nonlocal keep_parts
                if count:
                    flush()
                    parts.extend({"type": kind} for _ in range(count))
                    keep_parts = True

            def place_frames_of(group: FrameGroup) -> None:
                """One picture per frame of ``group``, each with the family's own words for when it was beside it
                (before the picture, or after it where the family writes them there)."""
                nonlocal keep_parts
                times = iter(group.times)
                for _ in range(group.count):
                    seconds = next(times, None)
                    mark = (
                        {"type": "text", "text": time_marker(seconds, pattern)}
                        if seconds is not None
                        else None
                    )
                    if mark is not None and not traits.frame_time_after:
                        flush()
                        parts.append(mark)
                    parts.append({"type": "image"})
                    if mark is not None and traits.frame_time_after:
                        parts.append(mark)
                    keep_parts = True

            for part in content:
                if isinstance(part, str):
                    part = {"type": "text", "text": part}
                if not isinstance(part, dict):
                    continue
                kind = part.get("type")
                if kind == "image_url":
                    # excess image placeholders beyond max_images are skipped
                    if max_images is None or _image_count < max_images:
                        place("image")
                        _image_count += 1
                elif kind in ("video_url", "video_file"):
                    if native_video:
                        # the processor's own video placeholder, in place: the frames reach the model as
                        # pixel_values_videos
                        place("video")
                    elif place_frames:
                        place_frames_of(next(in_place, FrameGroup(0)))
                    elif not _video_emitted:
                        # deferred to the END of this message: image_paths is [images] + [frames]
                        _emit_video_frames_here = True
                elif kind in ("input_audio", "audio_url"):
                    place("audio")
                elif kind == "text":
                    run.append(part.get("text", ""))
                if marker := part.get("_yunshu_cache_marker"):
                    # part of the text before it: a part of its own would be given the template's separator
                    if not run and parts and parts[-1]["type"] == "text":
                        parts[-1] = {**parts[-1], "text": parts[-1]["text"] + marker}
                    else:
                        run.append(marker)
                    keep_parts = True
                if kind == "text":
                    flush()
            if _emit_video_frames_here:
                _video_emitted = True
                place("image", _video_ph_total)
            if keep_parts:
                flush()
                out["content"] = parts
        return vlm_messages

    @staticmethod
    def normalize_tool_calls(tool_calls: list) -> list:
        """Tool-call argument JSON strings as dicts (what the chat template iterates); public form of
        ``_normalize_vlm_tool_calls``."""
        return PromptMixin._normalize_vlm_tool_calls(tool_calls)

    @staticmethod
    def _normalize_vlm_tool_calls(tool_calls: list) -> list:
        """Convert tool-call argument JSON strings to dicts so templates that
        iterate argument keys (GLM-4V etc.) don't raise on a string."""
        import json as _json

        patched = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                patched.append(tc)
                continue
            func = tc.get("function")
            if isinstance(func, dict) and (
                func.get("arguments") is None or isinstance(func.get("arguments"), str)
            ):
                try:
                    parsed = _json.loads((func.get("arguments") or "").strip() or "{}")
                except Exception:
                    parsed = {"value": func["arguments"]}
                tc = dict(tc)
                tc["function"] = dict(func)
                tc["function"]["arguments"] = (
                    parsed
                    if isinstance(parsed, dict)
                    else {}
                    if parsed is None
                    else {"value": parsed}
                )
            patched.append(tc)
        return patched

    def supports_native_tools(self) -> bool:
        """True when the chat template renders a ``tools`` variable itself
        (Qwen3.x: ``<tool_call><function=...><parameter=...>``). The gateway
        then passes tool definitions here instead of injecting a generic tool
        system prompt."""
        return any(
            isinstance(t, str) and "tools" in t
            for t in (
                getattr(self._tokenizer, "chat_template", None),
                getattr(self._processor, "chat_template", None),
            )
        )

    def _request_template_extra(self, kwargs: dict) -> dict | None:
        """Per-request chat-template variables: ``reasoning_effort`` (when the
        template supports it) and native ``tools``. Pops them from ``kwargs``;
        the result is passed explicitly to every template helper and is part
        of their cache keys."""
        extra = dict(self._template_effort_extra(kwargs) or {})
        ctk = kwargs.get("chat_template_kwargs")
        if isinstance(ctk, dict) and ctk.get(answer_now.KEY):
            extra[answer_now.KEY] = ctk[answer_now.KEY]
            # a model trained to always open <think> (Qwen3.5-2B, Flash-Next) opens a second block after the
            # empty one and reasons for the whole budget: the opener is not allowed
            opener = self._reasoning_markers()[0]
            if opener is not None:
                kwargs["suppress_tokens"] = sorted(
                    {*(kwargs.get("suppress_tokens") or []), opener}
                )
        tools = kwargs.pop("tools", None)
        choice = kwargs.pop("tool_choice", None)
        parallel = kwargs.pop("parallel_tool_calls", True)
        if tools:
            extra["tools"] = tools
            kwargs["_tool_recovery_tools"] = tools
            from .structural_tag import is_lazy_constraint
            from .tool_call_grammar import is_forced, normalize_tool_choice

            lazy = is_lazy_constraint(kwargs.get("json_schema"))
            if lazy and is_forced(choice):
                raise ValueError(
                    "structural_tag cannot be combined with forced tool_choice"
                )
            if is_forced(choice):
                if not lazy:
                    # a forced call is the whole reply: the response format does not apply to it
                    kwargs["json_schema"] = kwargs["grammar"] = None
                choice = normalize_tool_choice(choice)
                if choice != "none":
                    kwargs["_tool_spec"] = {
                        "tools": tools,
                        "tool_choice": choice,
                        "parallel": parallel is not False,
                    }
            elif normalize_tool_choice(choice) != "none" and not lazy:
                self._join_tools_and_schema(kwargs, tools, parallel)
        return extra or None

    def _join_tools_and_schema(self, kwargs: dict, tools: Any, parallel: Any) -> None:
        """tool_choice auto with a response format: the reply is a tool call or follows the schema, as one grammar."""
        key = "json_schema" if kwargs.get("json_schema") is not None else "grammar"
        spec = kwargs.get(key)
        if spec is None:
            return
        from . import tool_schema_union as union

        reason = union.unsupported_reason(spec)
        if reason:
            raise ValueError(f"tool calls and response_format / grammar: {reason}")
        kwargs[key] = union.union_spec(self, tools, spec, parallel is not False)

    def _template_effort_extra(self, kwargs: dict) -> dict | None:
        """Move ``reasoning_effort`` into the chat template when it supports it.

        Qwen3.8's template takes ``reasoning_effort`` (low / medium / xhigh)
        and changes how the model reasons; mapping it to a thinking-token cap
        instead would keep the model at the template default and cut it off.
        Pops the key from ``kwargs`` so no budget mapping runs afterwards.
        """
        effort = kwargs.get("reasoning_effort")
        if effort is None:
            ctk = kwargs.get("chat_template_kwargs") or {}
            effort = ctk.get("reasoning_effort") if isinstance(ctk, dict) else None
        if effort is None:
            return None
        from .output_limits import THINKING_OFF_EFFORTS

        if str(effort).strip().lower() in THINKING_OFF_EFFORTS:
            kwargs.pop("reasoning_effort", None)  # thinking off, not a template rung
            return None
        supported = getattr(self, "_template_has_effort", None)
        if supported is None:
            texts = [
                getattr(self._tokenizer, "chat_template", None),
                getattr(self._processor, "chat_template", None),
            ]
            supported = any(
                isinstance(t, str) and "reasoning_effort" in t for t in texts
            )
            self._template_has_effort = supported
            from .model_card import reasoning_levels

            self._template_effort_levels = next(
                (
                    lv
                    for t in texts
                    if isinstance(t, str) and (lv := reasoning_levels(t)[0])
                ),
                [],
            ) or list(
                self._chat_profile().effort_levels
                if hasattr(self, "_chat_profile")
                else ()
            )  # a template the regexes do not read: the probed rungs
        if not supported:
            return None  # its switch, if it has one: _effort_as_switch
        kwargs.pop("reasoning_effort", None)
        # The template rejects levels it does not list (Qwen3.8 has no "high"): map the
        # OpenAI ladder onto the template's own.
        from .model_card import normalize_effort

        return {
            "reasoning_effort": normalize_effort(
                str(effort), getattr(self, "_template_effort_levels", [])
            )
        }

    def _effort_as_switch(
        self, enable_thinking: bool | None, kwargs: dict
    ) -> bool | None:
        """An effort asks for reasoning: where the template has a switch and no efforts, and would stay off by itself
        (MiniCPM-o 5.5), it is the switch. It was ignored there, and the model answered without a thought. Called after
        ``_request_template_extra``, which takes the effort away from a template that has them."""
        effort = kwargs.get("reasoning_effort")
        if effort is None and isinstance(kwargs.get("chat_template_kwargs"), dict):
            effort = kwargs["chat_template_kwargs"].get("reasoning_effort")
        if (
            enable_thinking is not None
            or effort is None
            or getattr(self, "_template_has_effort", False)
            or self._default_enable_thinking(None) is not False
        ):
            return enable_thinking
        return True

    def _thinking_off_effort(
        self, enable_thinking: bool | None, template_extra: dict | None = None
    ) -> dict:
        """The template effort a thinking-off request renders for a template that has no thinking switch but an effort ladder with
        a "none" rung (Inkling-2: ``reasoning_effort`` none ... max); the profile read it from the template. An explicit
        ``reasoning_effort`` in the request overrides it later. Not for an answer-now request (a compaction summary): it renders
        the conversation's own prefix, and the effort sits at the START of this template, so a rung there would change every
        token of the prefix and lose its cache (responses_compact_long_history: cached 0 of 21884)."""
        if enable_thinking is not False or (
            template_extra and answer_now.KEY in template_extra
        ):
            return {}
        chat_profile = getattr(self, "_chat_profile", None)
        profile = chat_profile() if chat_profile is not None else None
        if (
            profile is not None
            and profile.thinking_switch is None
            and "none" in profile.effort_levels
        ):
            return {"reasoning_effort": "none"}
        return {}

    def _prepare_template_messages(self, messages: list[dict]) -> list[dict]:
        """Role remap, family adapter and special-token defusing: every text render of a
        conversation (generation, ``/tokenize``, ``/apply-template``) starts here."""
        # The text-only chat path: role
        # normalization, family adapter, and the assistant-prefill gate
        # — without them a `developer`/`function` role or a mid-conversation system message
        # raised in the template and collapsed to the lossy plaintext fallback, and an
        # assistant prefill restarted the answer.
        if any(m.get("role") in ("developer", "function") for m in messages):
            _remapped = []
            for _m in messages:
                _r = _m.get("role")
                if _r in ("developer", "function"):
                    _m = dict(_m)
                    _m["role"] = "system" if _r == "developer" else "tool"
                _remapped.append(_m)
            messages = _remapped
        try:
            from yunshu_engine.message_adapter import adapt_messages

            if registry.traits(self._config.get("model_type")).adapt_messages:
                messages = adapt_messages(
                    messages,
                    self.model_name,
                    chat_template_text(
                        getattr(self, "_tokenizer", None),
                        getattr(self, "_processor", None),
                    ),
                    str(self._config.get("model_type") or ""),
                )
        except Exception:
            logger.debug("VLM message adapter failed", exc_info=True)
        from .text_utils import close_dangling_think

        messages = close_dangling_think(messages)
        messages = neutralize_special_text(messages, getattr(self, "_tokenizer", None))
        # argument strings as the dicts templates iterate: a count must render what generation renders
        return [
            {**m, "tool_calls": self._normalize_vlm_tool_calls(m["tool_calls"])}
            if isinstance(m.get("tool_calls"), list)
            else m
            for m in messages
        ]

    def _template_messages_clean(self, messages: list[dict]) -> list[dict]:
        """The ``{role, content, tool fields}`` list handed to ``apply_chat_template``."""
        clean = []
        for msg in messages:
            _c = {
                "role": msg.get("role", "user"),
                "content": self._extract_text(msg.get("content", "")),
            }
            _c.update(self._tool_fields(msg))
            clean.append(_c)
        return clean

    def _tool_fields(self, msg: dict) -> dict:
        """The fields of a message beside role and content that a chat template reads (both render paths)."""
        fields: dict = {}
        calls = msg.get("tool_calls")
        if isinstance(calls, list):
            fields["tool_calls"] = self._normalize_vlm_tool_calls(calls)
        for key in ("tool_call_id", "name", "reasoning_content", "thinking"):
            if msg.get(key):
                fields[key] = msg[key]
        return fields

    def _template_messages(self, messages: list[dict]) -> list[dict]:
        """Exactly the messages generation passes to ``apply_chat_template``."""
        return self._template_messages_clean(self._prepare_template_messages(messages))

    def count_prompt_tokens(self, messages: list[dict]) -> int:
        """Tokens of ``messages`` rendered through the chat template (0 before the tokenizer loads)."""
        tok = self.tokenizer
        if tok is None:
            return 0
        return len(tok.encode(self._format_prompt(messages)))

    def template_messages(self, messages: list[dict]) -> list[dict]:
        """Public form of ``_template_messages`` (routers must not read the private one)."""
        return self._template_messages(messages)

    _parts_by_template: tuple[Any, bool] | None = None

    def _template_wants_parts(self, apply: Callable[..., Any]) -> bool:
        """Whether the chat template writes a message's text properly only when its content is a list of parts, the
        form the processors hand it. A string content is printed as nothing by some (Idefics3 / SmolVLM: the model was
        asked nothing at all) and behind the template's own indentation by others (Granite vision)."""
        owner = getattr(apply, "__self__", apply)
        # only a template that tells a part's type can want parts; a processor keeps its template on its tokenizer
        source = getattr(owner, "chat_template", None) or getattr(
            getattr(owner, "tokenizer", None), "chat_template", None
        )
        if not isinstance(source, str) or "type" not in source:
            return False
        if self._parts_by_template is not None and self._parts_by_template[0] is owner:
            return self._parts_by_template[1]
        mark = "yunshu-template-probe"
        wants = False
        try:
            options = {"tokenize": False, "add_generation_prompt": True}
            plain = apply([{"role": "user", "content": mark}], **options)
            content = [{"type": "text", "text": mark}]
            listed = apply([{"role": "user", "content": content}], **options)
            wants = mark in listed and (
                mark not in plain
                # the same prompt but for white space the string form adds
                or (
                    len(listed) < len(plain)
                    and "".join(listed.split()) == "".join(plain.split())
                )
            )
        except Exception:  # noqa: BLE001 - a template that needs more than this renders as before
            logger.debug("chat template probe failed", exc_info=True)
        self._parts_by_template = (owner, wants)
        return wants

    def _render_chat(
        self,
        apply: Callable[..., Any],
        clean: list[dict],
        enable_thinking: bool | None,
        template_extra: dict | None,
        num_audios: int = 0,
    ) -> str:
        """``clean`` through ``apply`` (a tokenizer's or processor's ``apply_chat_template``) with the switches of
        this request: thinking, effort, tools, answer-now and assistant prefill. Text and media prompts both end here."""
        # assistant-prefill gate: a trailing assistant message with non-empty STRING content means "continue THIS
        # turn" (Anthropic/OpenAI prefill); add_generation_prompt=True would close the prefill and restart the answer.
        # Use continue_final_message, with the retry when the template rejects it (null / tool_calls-only trailing
        # assistant: the normal add_generation_prompt).
        _last = clean[-1] if clean else None
        _is_prefill = (
            _last is not None
            and _last.get("role") == "assistant"
            and isinstance(_last.get("content"), str)
            and _last["content"] != ""
        )
        if self._template_wants_parts(apply):
            clean = [
                {**m, "content": [{"type": "text", "text": m["content"]}]}
                if isinstance(m.get("content"), str)
                else m
                for m in clean
            ]
        tpl_kwargs: dict = {"tokenize": False}
        if _is_prefill:
            tpl_kwargs["continue_final_message"] = True
        else:
            tpl_kwargs["add_generation_prompt"] = True
        if enable_thinking is not None:
            tpl_kwargs["enable_thinking"] = enable_thinking
            tpl_kwargs.update(
                self._thinking_off_effort(enable_thinking, template_extra)
            )
        if num_audios > 0:
            tpl_kwargs["num_audios"] = num_audios
        _extra, _now = answer_now.split(template_extra)
        tpl_kwargs.update(_extra or {})

        def render() -> str:
            if _now and not _is_prefill:
                return cast(
                    str,
                    answer_now.render(
                        lambda **kw: apply(clean, **kw), tpl_kwargs, _now
                    ),
                )
            return cast(str, apply(clean, **tpl_kwargs))

        while True:
            try:
                return render()
            except jinja2.exceptions.TemplateError as e:
                # a template's raise_exception raises exactly this class; a broken template raises a subclass
                if type(e) is not jinja2.exceptions.TemplateError:
                    raise
                raise TemplateRefusalError(f"{TemplateRefusalError.prefix}{e}") from e
            except (TypeError, ValueError) as e:
                _es = str(e)
                if "continue_final_message" in _es and tpl_kwargs.pop(
                    "continue_final_message", None
                ):
                    tpl_kwargs["add_generation_prompt"] = False
                elif "enable_thinking" in _es and "enable_thinking" in tpl_kwargs:
                    tpl_kwargs.pop("enable_thinking")
                # Gemma4Processor counts the audio parts and passes num_audios itself: a second one is a TypeError
                elif "num_audios" in _es and "num_audios" in tpl_kwargs:
                    tpl_kwargs.pop("num_audios")
                else:
                    raise

    def _format_prompt(
        self,
        messages: list[dict],
        enable_thinking: bool | None = None,
        template_extra: dict | None = None,
    ) -> str:
        messages = self._prepare_template_messages(messages)

        if self._tokenizer is not None and hasattr(
            self._tokenizer, "apply_chat_template"
        ):
            try:
                text = self._render_chat(
                    self._tokenizer.apply_chat_template,
                    self._template_messages_clean(messages),
                    enable_thinking,
                    template_extra,
                )
                if text:
                    return text
            except TemplateRefusalError:
                raise
            except Exception as exc:
                # A model that has a chat template must be prompted with it; a
                # silent plaintext prompt gives the model a format it was never
                # trained on and the caller no hint why answers degrade.
                if getattr(self._tokenizer, "chat_template", None):
                    raise ValueError(f"Chat template failed: {exc}") from exc
                logger.debug("apply_chat_template failed", exc_info=True)

        logger.warning(
            "Model %s has no chat template; using a plain 'Role: text' prompt",
            getattr(self, "model_name", "?"),
        )
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = self._extract_text(msg.get("content", ""))
            parts.append(f"{role.capitalize()}: {content}")
        parts.append("Assistant:")
        return "\n".join(parts)

    def _tokenize_with_cache(
        self,
        messages: list[dict],
        enable_thinking: bool | None = None,
        template_extra: dict | None = None,
    ) -> mx.array:
        """Format prompt and tokenize, using the text prompt cache to skip work.

        Caches the tokenizer.encode() result keyed by a stable hash of the
        message content. On cache hit, skips _format_prompt() + encode().
        """
        cache_key = _VLMTextPromptCache._compute_messages_hash(
            messages,
            enable_thinking,
        )
        if template_extra:
            cache_key = f"{cache_key}|{json.dumps(template_extra)}"

        cached_ids = self._text_prompt_cache.get_token_ids(cache_key)
        if cached_ids is not None:
            logger.debug("VLM text prompt cache hit: %d tokens", len(cached_ids))
            return mx.array(cached_ids)

        prompt_text = self._format_prompt(
            messages, enable_thinking=enable_thinking, template_extra=template_extra
        )
        # Avoid double-BOS: prompt_text came from apply_chat_template(tokenize=False),
        # which already injected the literal bos_token for BOS-prepending models
        # (Gemma-3-VL, Llama-3.2-Vision, Pixtral). A bare encode() defaults to
        # add_special_tokens=True → a SECOND BOS into the model input, corrupting
        # the first-token distribution. Mirror the guard in _count_text_tokens /
        # _encode_prompt (sibling-sweep: this third encode site was missed).
        bos = getattr(self._tokenizer, "bos_token", None)
        _add_special = not (
            isinstance(bos, str) and bos and prompt_text.startswith(bos)
        )
        # Exact reuse of the tokens of an earlier prompt's prefix ending at a
        # non-normalized <|im_end|> (multi-turn follow-ups); full encode otherwise.
        token_ids = self._text_prompt_cache.prefix_tokens.encode(
            self._tokenizer, prompt_text, add_special_tokens=_add_special
        )

        self._text_prompt_cache.put_token_ids(cache_key, token_ids)
        logger.debug("VLM text prompt cache miss: tokenized %d tokens", len(token_ids))
        return mx.array(token_ids)

    def _apply_vlm_template_with_cache(
        self,
        messages: list[dict],
        enable_thinking: bool | None = None,
        num_audios: int = 0,
        max_images: int | None = None,
        template_extra: dict | None = None,
        frame_groups: list[FrameGroup] | None = None,
    ) -> str:
        """Apply VLM processor chat template with caching.

        Caches the _processor.apply_chat_template() result for the VLM vision
        path. On cache hit, skips the template application entirely.

        Args:
            max_images: Limits image placeholders in the template to match the
                actual number of image paths that will be passed to the model.
                Critical for the arch single_image_only_types where _extract_images()
                truncates to 1 image but messages may contain multiple image_url
                entries.
        """
        # Build cache key from messages + template kwargs, key order included: a template writes it
        key_parts = [json.dumps(compact(messages), ensure_ascii=False)]
        if enable_thinking is not None:
            key_parts.append(f"thinking={enable_thinking}")
        if num_audios > 0:
            key_parts.append(f"audios={num_audios}")
        if max_images is not None:
            key_parts.append(f"max_images={max_images}")
        if frame_groups:
            # the frames and when each was both shape the render, so both belong in the key
            key_parts.append(f"frames={[(g.count, g.times) for g in frame_groups]}")
        extra = template_extra or {}
        if extra:
            key_parts.append(json.dumps(extra))
        cache_key = hashlib.blake2b(
            "|".join(key_parts).encode(),
            digest_size=16,
        ).hexdigest()

        cached = self._text_prompt_cache.get_template_text(cache_key)
        if cached is not None:
            logger.debug("VLM template cache hit: %d chars", len(cached))
            return cast("str", cached)

        vlm_messages = self._build_vlm_messages(
            self._prepare_template_messages(messages),
            max_images=max_images,
            frame_groups=frame_groups,
        )
        tokenizer: Any = getattr(self, "_tokenizer", None)
        vlm_messages = self._tool_media_to_user_turn(vlm_messages)
        vlm_messages = self._media_as_text_where_needed(vlm_messages)
        if self._tokenizer_places_media(vlm_messages):
            # the renderer of the text path (the family's chat encoder included): the same prompt, plus placeholders
            template_text = self._render_chat(
                tokenizer.apply_chat_template, vlm_messages, enable_thinking, extra
            )
        else:
            try:
                processor: Any = self._processor
                template_text = self._render_chat(
                    processor.apply_chat_template,
                    vlm_messages,
                    enable_thinking,
                    extra,
                    num_audios=num_audios,
                )
            except TemplateRefusalError:
                raise
            except (ValueError, AttributeError) as e:
                # Some omni processors (e.g. NVIDIA Nemotron-Omni) ship no chat template on the PROCESSOR, it lives
                # on the tokenizer
                if not getattr(tokenizer, "chat_template", None):
                    raise
                logger.info(
                    "Processor lacks a chat template (%s); using the tokenizer's",
                    str(e)[:80],
                )
                template_text = self._render_chat(
                    tokenizer.apply_chat_template, vlm_messages, enable_thinking, extra
                )

        self._text_prompt_cache.put_template_text(cache_key, template_text)
        logger.debug(
            "VLM template cache miss: applied template (%d chars)", len(template_text)
        )
        return cast(str, template_text)

    def _media_as_text_where_needed(self, messages: list[dict]) -> list[dict]:
        """A template may read a part list differently from a string outside user turns (Nemotron Omni prints a tool
        result's list as Python source, GLM drops a newline after it). There the content stays a string, with the
        placeholder the template writes in a user turn."""
        tokenizer: Any = getattr(self, "_tokenizer", None)
        if not isinstance(getattr(tokenizer, "chat_template", None), str):
            return messages
        out = messages
        for i, m in enumerate(messages):
            parts = m["content"]
            if m["role"] != "tool" or not isinstance(parts, list):
                continue
            blocks = {
                k: self._tool_placeholder_as_text(k)
                for k in {p["type"] for p in parts if p["type"] != "text"}
            }
            if not blocks or None in blocks.values():
                continue
            if out is messages:
                out = list(messages)
            out[i] = {
                **m,
                "content": "".join(
                    p["text"] if p["type"] == "text" else cast(str, blocks[p["type"]])
                    for p in parts
                ),
            }
        return out

    def _tool_media_to_user_turn(self, messages: list[dict]) -> list[dict]:
        """A template may write a tool result's image after it has closed the result (Gemma 4), where the model reads
        it as the start of its own turn and ends it. There the media of a run of tool results follow it in a user
        turn, in order, which the same model answers (as the Messages converter does for every model)."""
        out: list[dict] = []
        held: list[dict] = []
        for i, m in enumerate(messages):
            parts = m["content"]
            if m["role"] == "tool" and isinstance(parts, list):
                moved = [
                    p
                    for p in parts
                    if p["type"] != "text" and self._tool_media_lands_outside(p["type"])
                ]
                if moved:
                    held += moved
                    text = "".join(p["text"] for p in parts if p["type"] == "text")
                    kept = [p for p in parts if p not in moved and p["type"] != "text"]
                    body: Any = text or "[image result]"
                    if kept:
                        body = [{"type": "text", "text": body}, *kept]
                    m = {**m, "content": body}
            out.append(m)
            if held and (i + 1 == len(messages) or messages[i + 1]["role"] != "tool"):
                out.append({"role": "user", "content": held})
                held = []
        return out if out != messages else messages

    def _tool_media_lands_outside(self, kind: str) -> bool:
        """Whether the template writes a tool result's ``kind`` placeholder after the result's closing markers."""
        tokenizer: Any = getattr(self, "_tokenizer", None)
        if not isinstance(getattr(tokenizer, "chat_template", None), str):
            return False
        cache = self.__dict__.setdefault("_media_outside_probe", {})
        key = (id(tokenizer), tokenizer.chat_template, kind)
        if key not in cache:
            call = {
                "id": "c",
                "type": "function",
                "function": {"name": "f", "arguments": {}},
            }
            turns: list[dict] = [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": "", "tool_calls": [call]},
            ]
            marker = "yunshumarker"

            def tool(content: Any) -> str:
                result = {
                    "role": "tool",
                    "tool_call_id": "c",
                    "name": "f",
                    "content": content,
                }
                return cast(
                    str,
                    tokenizer.apply_chat_template(
                        [*turns, result], tokenize=False, add_generation_prompt=True
                    ),
                )

            cache[key] = False
            try:
                plain = tool(marker)
                listed = tool([{"type": "text", "text": marker}, {"type": kind}])
                after = listed[listed.index(marker) + len(marker) :]
                found = _MEDIA_TOKEN.search(after)
                between = after[: found.start()].strip() if found else ""
                closing = plain[plain.index(marker) + len(marker) :].lstrip()
                cache[key] = bool(between) and closing.startswith(between)
            except Exception:  # noqa: BLE001 - a probe the template rejects changes nothing
                logger.debug("tool media position probe failed", exc_info=True)
        return cast(bool, cache[key])

    def _tool_placeholder_as_text(self, kind: str) -> str | None:
        """The placeholder of ``kind`` to write into a tool result's string, or None when the template renders the
        part list as it renders a string (placeholders aside)."""
        tokenizer: Any = self._tokenizer
        cache = self.__dict__.setdefault("_media_tool_probe", {})
        key = (id(tokenizer), tokenizer.chat_template, kind)
        if key not in cache:
            call = {
                "id": "c",
                "type": "function",
                "function": {"name": "f", "arguments": {}},
            }
            turns: list[dict] = [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": "", "tool_calls": [call]},
            ]

            def render(messages: list[dict]) -> str:
                return cast(
                    str,
                    tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    ),
                )

            def tool(content: Any) -> str:
                return render(
                    [*turns, {"role": "tool", "tool_call_id": "c", "content": content}]
                )

            cache[key] = None
            try:
                block = "".join(
                    _MEDIA_TOKEN.findall(
                        render([{"role": "user", "content": [{"type": kind}]}])
                    )
                )
                listed = tool([{"type": "text", "text": "y"}, {"type": kind}])
                plain = tool("y")
                rest = listed.replace(block, "")
                stringified = "'type': " in listed
                # only whitespace differs: the list branch of the template is a slip, not a format of its own
                slip = rest != plain and "".join(rest.split()) == "".join(plain.split())
                if block and (stringified or slip):
                    cache[key] = block
            except Exception:  # noqa: BLE001 - a probe the template rejects changes nothing
                logger.debug("media tool-turn probe failed", exc_info=True)
        return cast("str | None", cache[key])

    def _tokenizer_places_media(self, messages: list[dict]) -> bool:
        """True when the tokenizer's chat template writes the same placeholders for the media kinds of ``messages``
        as the processor's template (or the processor has none). Media prompts then render exactly like text prompts.
        """
        kinds = sorted(
            {
                p["type"]
                for m in messages
                if isinstance(m["content"], list)
                for p in m["content"]
                if p["type"] in _MEDIA_PARTS.values()
            }
        )
        tokenizer: Any = getattr(self, "_tokenizer", None)
        template = getattr(tokenizer, "chat_template", None)
        if not isinstance(template, str) or not template:
            return False
        cache = self.__dict__.setdefault("_media_template_probe", {})
        key = (id(tokenizer), template, tuple(kinds))
        if key not in cache:

            def placeholders(renderer: Any, content: Any) -> list[str] | None:
                try:
                    text = renderer.apply_chat_template(
                        [{"role": "user", "content": content}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    return _MEDIA_TOKEN.findall(text)
                except Exception:  # noqa: BLE001 - a template that cannot render the probe does not place media
                    return None

            ok = True
            for kind in kinds:
                probe = [{"type": "text", "text": "x"}, {"type": kind}]
                mine = placeholders(tokenizer, probe)
                plain = placeholders(tokenizer, "x")
                theirs = placeholders(getattr(self, "_processor", None), probe)
                if (
                    mine is None
                    or plain is None
                    or len(mine) <= len(plain)
                    or (theirs is not None and theirs != mine)
                ):
                    ok = False
                    break
            cache[key] = ok
        return cast(bool, cache[key])

    @staticmethod
    def _extract_text(content) -> str:
        if isinstance(content, str):
            return content
        if (
            content is None
        ):  # an assistant tool-call turn: str(None) would render the word "None"
            return ""
        if isinstance(content, list):
            texts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    texts.append(part.get("text", ""))
                elif isinstance(part, str):
                    texts.append(part)
            return _text_separator(content).join(texts)
        return str(content)

    def _get_eos_ids(self) -> list[int]:
        """Tokenizer EOS plus generation_config / config eos_token_id (Gemma-4
        ends turns with <turn|>, which only generation_config lists)."""
        cached = getattr(self, "_eos_ids_cache", None)
        if cached is not None:
            return cast(list[int], cached)
        from .text_utils import get_eos_token_ids

        ids = set(get_eos_token_ids(getattr(self, "_tokenizer", None)))
        sources = [getattr(self, "_config", None) or {}]
        with contextlib.suppress(Exception):
            path = Path(getattr(self, "_model_path", "")) / "generation_config.json"
            if path.exists():
                sources.append(json.loads(path.read_text()))
        for src in sources:
            for cfg in (src, src.get("text_config") or {}):
                eid = cfg.get("eos_token_id") if isinstance(cfg, dict) else None
                if isinstance(eid, int):
                    ids.add(eid)
                elif isinstance(eid, list):
                    ids.update(i for i in eid if isinstance(i, int))
        self._add_template_turn_end(ids)
        self._add_encoder_stops(ids)
        self._eos_ids_cache = sorted(ids)
        return self._eos_ids_cache

    def _add_encoder_stops(self, ids: set[int]) -> None:
        """The stop tokens a family's chat encoder declares (``STOP_TOKENS``), for a release whose tokenizer and generation
        config name none (Yunmo-Next ends an answer with ``<|return|>``; without it the reply ran on into new turns)."""
        tok = getattr(self, "_tokenizer", None)
        cfg = getattr(self, "_config", None) or {}
        if tok is None:
            return
        from .arch import registry

        enc = registry.chat_encoder(cfg.get("model_type"))
        for text in getattr(enc, "STOP_TOKENS", ()) if enc is not None else ():
            try:
                token = tok.encode(text, add_special_tokens=False)
            except Exception:  # noqa: BLE001 - an aid, never a reason to fail a request
                continue
            if len(token) == 1:
                ids.add(int(token[0]))

    def _add_template_turn_end(self, ids: set[int]) -> None:
        """The token the chat template writes after an assistant turn ends the turn when the tokenizer and the generation config
        did not name it (a stray turn would run on into the next role). Not for a framed-message family (its message end is not
        the end of the reply) and never the reasoning close."""
        chat_profile = getattr(self, "_chat_profile", None)
        tok = getattr(self, "_tokenizer", None)
        if chat_profile is None or tok is None:
            return
        try:
            profile = chat_profile()
            end = profile.turn_end
            if not end or profile.frame is not None or end == profile.reasoning_close:
                return
            token = tok.encode(end, add_special_tokens=False)
        except Exception:  # noqa: BLE001 - an aid, never a reason to fail a request
            return
        if len(token) == 1 and int(token[0]) not in ids:
            ids.add(int(token[0]))
            from . import engagement

            engagement.count("turn_end_stop_from_template")
            logger.info(
                "Turn end %s (written by the chat template) added to the stop tokens",
                end,
            )

    def _generation_suppress_ids(self) -> list[int]:
        """``suppress_tokens`` from the checkpoint's generation_config.json (token ids the
        model's author bans from the output, e.g. audio/image placeholder tokens): the default
        when a request does not set its own."""
        cached = getattr(self, "_suppress_ids_cache", None)
        if cached is not None:
            return cast(list[int], cached)
        # Shared with the text path: a hub id resolves to its cached snapshot directory.
        from .generation_suppress import default_suppress_ids

        ids: list[int] = []
        with contextlib.suppress(Exception):
            ids = default_suppress_ids(
                getattr(self, "_model_path", None), getattr(self, "_tokenizer", None)
            )
        self._suppress_ids_cache = ids
        return self._suppress_ids_cache
