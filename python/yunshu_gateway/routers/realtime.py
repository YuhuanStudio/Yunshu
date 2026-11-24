from __future__ import annotations

"""Yunshu Realtime API router — WebSocket-based real-time inference.

Implements OpenAI Realtime API compatible WebSocket protocol for:
- Real-time text generation with streaming
- Real-time audio input/output (TTS/ASR)
- Function calling during conversation
- Conversation item management

Protocol: JSON events over WebSocket, following OpenAI's realtime API structure.
"""

import asyncio
import contextlib
import inspect
import json
import logging
import time
import uuid
from typing import Any, cast

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from yunshu_engine import settings

from .. import auth_guard, realtime_ga, realtime_secrets
from ..error_envelope import EngineStreamError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["realtime"])


# bound the per-connection input audio buffer. It is only drained by
# commit/clear/auto-commit, so a client that streams input_audio_buffer.append forever
# WITHOUT committing (legal when turn_detection is null) — or speaks continuously so
# server-VAD never hits the silence window — grows it without limit (and g711 input is
# 2x-amplified on decode). Any can_infer key can reach the WS, making this a memory-
# growth/DoS vector (the 36GB-Mac SIGABRT class). Default ~10MB ≈ 3.5 min @ 24kHz/16-bit
# — generous for a real utterance, bounded against runaway. Configurable.
def _max_input_audio_bytes() -> int:
    return settings.get("YUNSHU_REALTIME_MAX_INPUT_AUDIO_BYTES")


_OPENAI_STD_VOICES = {
    "alloy",
    "echo",
    "shimmer",
    "ash",
    "ballad",
    "coral",
    "sage",
    "verse",
}


def _is_valid_realtime_voice(value: object) -> bool:
    """Accept any voice valid on the realtime socket: the OpenAI standard set
    (cascade TTS) PLUS the native omni Talker speakers and their aliases. The old
    hardcoded {alloy,echo,shimmer} rejected the omni speakers (e.g. aiden) at the
    session level even though the per-response voice accepted them — this unifies it.
    """
    if not isinstance(value, str):
        return False
    v = value.strip().lower()
    if v in _OPENAI_STD_VOICES:
        return True
    try:
        from yunshu_engine.omni_engine import _OMNI_SPEAKERS, _VOICE_ALIASES

        return v in _OMNI_SPEAKERS or v in _VOICE_ALIASES
    except Exception:
        return False


def _default_turn_detection() -> dict:
    """Server-wide default server-VAD turn detection — env-tunable so a deployment
    can dial in the conversation feel without every client sending session.update.
    A client's session.update still overrides per-session.

    - silence_duration_ms: how long the user must pause before the model responds
      (lower = snappier, but risks cutting off mid-sentence pauses).
    - barge_in_min_ms: sustained speech needed to interrupt the model mid-reply
      (lower = easier to interrupt, but a cough/blip can kill a reply).
    - threshold / prefix_padding_ms: VAD sensitivity / lead-in kept before speech.
    """
    return {
        "type": "server_vad",
        "threshold": settings.get("YUNSHU_REALTIME_VAD_THRESHOLD"),
        "prefix_padding_ms": settings.get("YUNSHU_REALTIME_PREFIX_PADDING_MS"),
        "silence_duration_ms": settings.get("YUNSHU_REALTIME_SILENCE_MS"),
        "barge_in_min_ms": settings.get("YUNSHU_REALTIME_BARGE_IN_MS"),
    }


def _max_conversation_items() -> int:
    # cap conversation history. The input-audio buffer was bounded for exactly
    # this DoS class but left conversation.items unbounded — every turn appends user +
    # assistant (+ function_call) items and _build_messages replays the WHOLE history into
    # every prompt, so a client flooding conversation.item.create grows RSS without bound and
    # balloons per-prompt cost. Keep the most recent N (oldest evicted, see Conversation.add_item).
    return settings.get("YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS")


# ── Event types ──


class RealtimeEvent:
    """Event type constants for the realtime protocol."""

    SESSION_CREATED = "session.created"
    SESSION_UPDATED = "session.updated"
    CONVERSATION_CREATED = "conversation.created"
    RESPONSE_CREATED = "response.created"
    RESPONSE_AUDIO_DELTA = "response.audio.delta"
    RESPONSE_AUDIO_DONE = "response.audio.done"
    RESPONSE_AUDIO_TRANSCRIPT_DELTA = "response.audio_transcript.delta"
    RESPONSE_AUDIO_TRANSCRIPT_DONE = "response.audio_transcript.done"
    RESPONSE_TEXT_DELTA = "response.text.delta"
    RESPONSE_TEXT_DONE = "response.text.done"
    RESPONSE_FUNCTION_CALL_ARGUMENTS_DELTA = "response.function_call_arguments.delta"
    RESPONSE_FUNCTION_CALL_ARGUMENTS_DONE = "response.function_call_arguments.done"
    RESPONSE_DONE = "response.done"
    INPUT_AUDIO_BUFFER_COMMITTED = "input_audio_buffer.committed"
    INPUT_AUDIO_BUFFER_SPEECH_STARTED = "input_audio_buffer.speech_started"
    INPUT_AUDIO_BUFFER_SPEECH_STOPPED = "input_audio_buffer.speech_stopped"
    CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_COMPLETED = (
        "conversation.item.input_audio_transcription.completed"
    )
    ERROR = "error"


class _ResponseCancel(asyncio.Event):
    """A response's cancel event. Each engine call of the response gets its own ``child()``: a
    cancel of the response reaches every child, while an engine call that ends its own stream
    (orphan adoption sets the caller's event when a consumer stops reading) does not cancel the
    response's later work. The cascade's LLM stream set the shared event at its end and the TTS
    that followed stopped before its first chunk (0.1.6 release sweep: realtime voice, 0 bytes)."""

    def __init__(self) -> None:
        super().__init__()
        self._children: list[asyncio.Event] = []

    def child(self) -> asyncio.Event:
        ev = asyncio.Event()
        if self.is_set():
            ev.set()
        self._children.append(ev)
        return ev

    def set(self) -> None:
        super().set()
        for ev in self._children:
            ev.set()


def _event(event_type: str, **kwargs) -> dict:
    """Build a realtime event dict."""
    return {"type": event_type, "event_id": f"evt_{uuid.uuid4().hex[:16]}", **kwargs}


def _omni_realtime_enabled() -> bool:
    """Native-omni on the realtime socket. On by default whenever a speakable model
    is available — the served model has a Talker (reused, no second copy), or
    YUNSHU_OMNI_MODEL points at a dedicated one. ``YUNSHU_REALTIME_OMNI=off`` forces
    the ASR→LLM→TTS cascade; ``=on`` forces native on. A non-omni model has no Talker,
    so this is False for it → cascade, unchanged."""
    flag = settings.get("YUNSHU_REALTIME_OMNI")
    if flag in ("0", "false", "no", "off"):
        return False
    if flag in ("1", "true", "yes", "on"):
        return True
    if settings.get("YUNSHU_OMNI_MODEL"):
        return True
    try:
        from .omni import _shared_speakable_model

        return _shared_speakable_model() is not None
    except Exception:  # noqa: BLE001 - no engine yet → cascade
        return False


# Cached native-omni speech capability. None = not yet probed.
_OMNI_SPEECH_READY: bool | None = None


def _omni_speech_ready() -> bool:
    """True iff the configured omni model is actually loadable AND has a Talker.

    ``_omni_realtime_enabled()`` only checks the env flags; the configured
    ``YUNSHU_OMNI_MODEL`` may be a non-omni model (no Talker) or fail to load. In
    that case the realtime path must fall back to the ASR→LLM→TTS cascade rather
    than erroring — so ``YUNSHU_REALTIME_OMNI=1`` is safe to leave on with any
    model. The capability doesn't change at runtime, so the result is cached
    process-wide. ``load()`` runs on the calling thread (the same context the
    omni stream path already loads in) and is a cached no-op once the boot-time
    preload has run; in the no-Talker fallback it loads once, then caches False."""
    global _OMNI_SPEECH_READY
    if _OMNI_SPEECH_READY is not None:
        return _OMNI_SPEECH_READY
    try:
        from .omni import _get_omni_engine

        eng = _get_omni_engine()
        eng.load()  # idempotent; raises ValueError if the model has no Talker
        _OMNI_SPEECH_READY = getattr(eng, "model", None) is not None
    except Exception as e:
        logger.warning(
            "Native-omni speech unavailable (%s) — realtime will use the "
            "ASR→LLM→TTS cascade instead of native speech-to-speech.",
            e,
        )
        _OMNI_SPEECH_READY = False
    return _OMNI_SPEECH_READY


def _omni_realtime_active() -> bool:
    """The single predicate the realtime request paths branch on: env opted-in
    AND a Talker model is actually loadable. When env-enabled but the model can't
    speak, this is False and the path gracefully uses the ASR→LLM→TTS cascade.
    ``_omni_realtime_enabled()`` is checked first so the (cheap) env gate
    short-circuits before the (one-time, heavier) load probe."""
    return _omni_realtime_enabled() and _omni_speech_ready()


# Bound multi-turn omni context so the Thinker's prefill (and thus TTFT, the one
# latency axis that matters for the flagship) stays low even in long conversations.
_OMNI_HISTORY_MAX_CHARS = 1500

# Default voice persona — used only when the request carries no system message.
# Voice wants SHORT, spoken-style replies: a long monologue is poor voice UX, and on
# native omni the Talker can't outpace playback for long replies anyway, so a concise
# reply keeps the round-trip snappy. A user/Yunmo system message overrides this
# entirely; YUNSHU_OMNI_PERSONA overrides the default text (set it empty to disable).
_OMNI_DEFAULT_PERSONA = (
    "You are a warm, natural voice assistant. Speak the way people talk in "
    "conversation: concise — usually a sentence or two. Get to the point, skip "
    "lists and boilerplate, and don't recite your capabilities unless asked. "
    "Reply in the same language the user spoke."
)


def _omni_persona() -> str:
    """The default voice persona; YUNSHU_OMNI_PERSONA overrides it (empty = none)."""
    val = settings.get("YUNSHU_OMNI_PERSONA")
    return _OMNI_DEFAULT_PERSONA if val is None else val.strip()


def _omni_history_transcript(messages: list[dict], *, exclude_last_user: bool) -> str:
    """Compact transcript of PRIOR user/assistant turns for multi-turn omni
    context. Bounded to the most recent ``_OMNI_HISTORY_MAX_CHARS`` (kept from the
    tail) so growing history can't inflate TTFT without limit.

    ``exclude_last_user`` drops the trailing user turn (the text-in path emits it
    separately as the live query); the speech-in path keeps all text turns since
    its live query is the raw audio, not text in ``messages``."""
    turns = [
        m
        for m in messages
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    if exclude_last_user and turns and turns[-1].get("role") == "user":
        turns = turns[:-1]
    lines = [
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        for m in turns
    ]
    text = "\n".join(lines)
    if len(text) > _OMNI_HISTORY_MAX_CHARS:
        # keep the most recent context; mark the elision so the model knows it's mid-convo
        text = "…\n" + text[-_OMNI_HISTORY_MAX_CHARS:]
    return text


def _messages_to_omni_prompt(messages: list[dict]) -> str:
    """Flatten the chat-message list into a single prompt for the omni model.

    OmniEngine.stream takes one text turn (+ optional media), so we build:
    persona (system) + a bounded transcript of prior turns + the latest user text.
    Single-turn conversations collapse to just the user text (unchanged), so this
    only adds context when there IS prior history."""
    sys_parts = [
        m["content"] for m in messages if m.get("role") == "system" and m.get("content")
    ]
    user_parts = [
        m["content"] for m in messages if m.get("role") == "user" and m.get("content")
    ]
    if not user_parts:
        return ""
    last_user = user_parts[-1]
    history = _omni_history_transcript(messages, exclude_last_user=True)
    body = f"{history}\nUser: {last_user}" if history else last_user
    persona = " ".join(sys_parts).strip() if sys_parts else _omni_persona()
    if persona:
        return f"{persona}\n\n{body}".strip()
    return body


def _omni_tools_prompt(tools: list[dict], tool_choice: str | dict = "auto") -> str:
    """Build the system-instruction text that tells the omni Thinker which tools
    are available and to emit ``<tool_call>{…}</tool_call>`` markup, mirroring the
    cascade/chat tool-injection text (the same markup ``parse_tool_calls`` expects).

    The native-omni path feeds OmniEngine.stream a single prompt string rather than
    a chat-message list, so the tool description is prepended to that prompt instead
    of injected as a system message. Honors ``tool_choice``: "none" forbids calls,
    a named/dict choice forces a specific tool, "required" demands at least one,
    "auto" (default) lets the model decide. Returns "" when there are no tools.

    Tolerates both the flat Realtime tool shape ({"type","name","description",
    "parameters"}) and the nested chat shape ({"type","function":{…}})."""
    if not tools:
        return ""
    if tool_choice == "none":
        # tools exist but the model must NOT call them this turn.
        return (
            "You have access to tools, but you must NOT call any tools in this "
            "response. Respond to the user directly using your own knowledge."
        )
    fmt_example = (
        'Format: <tool_call>{"name": "<tool_name>", "arguments": '
        "{<args_json>}}</tool_call>"
    )
    lines = [
        "You have access to the following tools. When you need to call a tool, "
        'output a tool call as: <tool_call>{"name": "function_name", '
        '"arguments": {...}}</tool_call>',
        "Available tools:",
    ]
    for t in tools:
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name", "")
        if not name:
            continue
        lines.append(f"- {name}: {fn.get('description', '') or ''}")
        params = fn.get("parameters")
        if params:
            lines.append(f"  Parameters: {params}")
    forced_name = None
    if isinstance(tool_choice, dict):
        _fn = tool_choice.get("function")
        forced_name = (
            (_fn or {}).get("name") if isinstance(_fn, dict) else None
        ) or tool_choice.get("name")
    if forced_name:
        lines.append(
            f"You MUST call the tool '{forced_name}'. Do not respond with text — "
            f"only output a tool call. {fmt_example}"
        )
    elif tool_choice == "required":
        lines.append(
            "You MUST call at least one of the provided tools. Do NOT respond with "
            f"only text — use a tool. {fmt_example}"
        )
    else:  # "auto" / None
        lines.append(
            "Decide whether to call a tool based on the user's request. If you can "
            f"answer directly, do so. If you need a tool, use it. {fmt_example}"
        )
    return "\n".join(lines)


def _with_tools_system(
    messages: list[dict], tools: list[dict], tool_choice: str | dict = "auto"
) -> list[dict]:
    """Cascade path without native template tools: the declared Realtime tools join the
    leading system message (chat templates accept one system turn, at the start).
    No tools -> ``messages`` unchanged."""
    text = _omni_tools_prompt(tools, tool_choice)
    if not text:
        return messages
    if messages and messages[0].get("role") == "system":
        first = messages[0]
        content = first.get("content")
        if isinstance(content, str):
            merged = f"{content}\n\n{text}" if content else text
            return [{**first, "content": merged}, *messages[1:]]
        if isinstance(content, list):
            parts = [*content, {"type": "text", "text": text}]
            return [{**first, "content": parts}, *messages[1:]]
    return [{"role": "system", "content": text}, *messages]


def _chat_tools(tools: list[dict]) -> list[dict]:
    """Realtime's flat function tools in the chat-completions shape the engine's chat
    template renders natively."""
    out = []
    for t in tools or []:
        if t.get("type", "function") != "function" or not t.get("name"):
            continue
        fn = {"name": t["name"]}
        if t.get("description"):
            fn["description"] = t["description"]
        fn["parameters"] = t.get("parameters") or {"type": "object", "properties": {}}
        out.append({"type": "function", "function": fn})
    return out


def _chat_tool_choice(choice):
    """Realtime ``{"type": "function", "name": X}`` -> chat ``{"type": "function",
    "function": {"name": X}}``; strings pass through."""
    if isinstance(choice, dict) and choice.get("name") and "function" not in choice:
        return {"type": "function", "function": {"name": choice["name"]}}
    return choice


def _f32_to_pcm16_bytes(wav_f32) -> bytes:
    """float32 [-1,1] mono ndarray → int16 little-endian PCM bytes (24 kHz)."""
    import numpy as np

    arr = np.asarray(wav_f32, dtype=np.float32).reshape(-1)
    return (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _omni_system_text(messages: list[dict]) -> str:
    """Persona + bounded prior-turn transcript — the text turn used when the
    user's RAW audio is the actual query (native speech-in). The audio isn't in
    ``messages`` as text, so all prior text turns are kept as conversation context
    (multi-turn continuity); single-turn collapses to persona only (unchanged)."""
    persona = (
        " ".join(
            m["content"]
            for m in messages
            if m.get("role") == "system" and m.get("content")
        ).strip()
        or _omni_persona()
    )
    history = _omni_history_transcript(messages, exclude_last_user=False)
    if history:
        return f"{persona}\n\n{history}".strip() if persona else history
    return persona


def _write_pcm16_wav(pcm: bytes, rate: int) -> str:
    """Write mono int16 PCM bytes to a temp WAV file; return its path."""
    import tempfile
    import wave

    fd, path = tempfile.mkstemp(suffix=".wav")
    import os as _os

    _os.close(fd)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return path


# ── Optional neural VAD (Silero via mlx-audio) ──────────────────────────────
# Default turn detection is the energy-RMS heuristic in _run_vad (zero deps). Set
# YUNSHU_REALTIME_VAD=silero to use Silero instead: far fewer false triggers, and
# it makes the OpenAI `threshold` config a real speech-probability (the RMS path
# has to fudge it as threshold*0.05). Lazy-loaded once, shared across sessions.
SILERO_VAD_RATE = 16000  # we resample input to 16 kHz for Silero
_silero_vad = None  # the loaded model (or False if load failed)
_SILERO_REPO = "mlx-community/silero-vad"


def _silero_vad_enabled() -> bool:
    return settings.get("YUNSHU_REALTIME_VAD") == "silero"


def _get_silero_vad():
    """Lazy-load the Silero VAD model. Returns the model, or None if disabled or
    the load fails (caller falls back to the energy heuristic)."""
    global _silero_vad
    if _silero_vad is None:
        if not _silero_vad_enabled():
            return None
        try:
            import mlx_audio.vad as _vad

            _silero_vad = _vad.load(settings.get("YUNSHU_REALTIME_VAD_MODEL"))
            logger.info("Realtime VAD: Silero loaded (%s).", _SILERO_REPO)
        except Exception:
            logger.warning(
                "Silero VAD load failed — falling back to energy VAD", exc_info=True
            )
            _silero_vad = False  # sentinel: don't retry every chunk
    return _silero_vad or None


def _accepts_language(fn) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "language" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


async def _run_on_mlx(fn, *args):
    """Run ``fn`` on the engine's single MLX executor thread (all MLX work is serialized
    there); where MLX is not installed there is nothing to serialize against."""
    try:
        from yunshu_engine.mlx_executor import get_mlx_executor
    except ImportError:
        return fn(*args)
    return await asyncio.get_running_loop().run_in_executor(
        get_mlx_executor(), fn, *args
    )


def _strip_wav_header(data: bytes) -> bytes:
    """Return raw PCM, stripping a leading RIFF/WAVE header if present.

    synthesize_stream() prepends a 44-byte WAV header to its FIRST chunk and
    synthesize() returns a full WAV file, but the OpenAI Realtime protocol requires
    response.audio.delta payloads to be RAW PCM16. Forwarding the header made the
    client decode it as garbage samples AND — since 44 isn't a multiple of 2 — misalign
    every 16-bit sample boundary for the whole turn (white-noise playback).
    """
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        off = 12
        while off + 8 <= len(data):
            cid = data[off : off + 4]
            sz = int.from_bytes(data[off + 4 : off + 8], "little")
            if cid == b"data":
                return data[off + 8 :]
            off += 8 + sz + (sz & 1)
        return data[44:]  # fallback: standard 44-byte PCM header
    return data


# ── Session model ──


class Voice(str):
    ALLOY = "alloy"
    ECHO = "echo"
    SHIMMER = "shimmer"


def _coerce_max_response_tokens(value, fallback: int) -> int:
    """Coerce a Realtime `max_response_output_tokens` to an int the engine can use.

    OpenAI allows the literal string "inf" (and clients may send int/None); a raw str
    reaching stream_chat(max_tokens=) crashes mlx-lm (it compares the token counter
    against a str). "inf"/None → a large finite cap; other non-ints → int() or the
    fallback. Shared by SessionConfig.update and the per-response override path so they
    can't drift (the response.create path used to skip this entirely)."""
    if value in ("inf", None):
        return 1 << 20
    if isinstance(value, bool) or not isinstance(value, int):
        try:
            return int(value)
        except (TypeError, ValueError):
            return fallback
    return value


class SessionConfig:
    """Mutable session state for a realtime connection."""

    # Supported audio formats
    SUPPORTED_AUDIO_FORMATS = {"pcm16", "g711_ulaw", "g711_alaw"}

    def __init__(self):
        self.id = f"sess_{uuid.uuid4().hex[:16]}"
        self.model = "default"
        self.modalities = ["text"]
        self.voice = Voice.ALLOY
        self.input_audio_format = "pcm16"
        self.output_audio_format = "pcm16"
        self.turn_detection = _default_turn_detection()
        # {"type": "near_field" | "far_field"} or None: input noise reduction before VAD / ASR.
        self.input_audio_noise_reduction: dict | None = None
        # {"model": ..., "language": ..., "prompt": ...} or None: which loaded ASR model
        # transcribes committed audio, and in which language.
        self.input_audio_transcription: dict | None = None
        self.max_response_output_tokens = 4096
        self.temperature = (
            0.7  # as reported to clients; the sampler uses _explicit_sampling
        )
        # Sampling fields a client set on this session; the rest follow the model's defaults.
        self._explicit_sampling: set[str] = set()
        self.tools: list[dict] = []
        # tool_choice — "auto" (model decides), "none" (forbid tool calls this
        # turn → plain text), "required", or a {"type":"function","function":{"name":…}} dict.
        # MUST be defined here so update()'s hasattr gate accepts a session.update for it.
        self.tool_choice: str | dict = "auto"
        self.instructions: str = ""  # System instructions for response.create
        # Sampling params read by _generate_response via getattr. They MUST be
        # defined here or update()'s `hasattr` gate silently drops a client's
        # session.update for them, locking them to the engine defaults forever.
        self.top_p = 1.0
        self.top_k = 0
        self.min_p = 0.0
        self.repetition_penalty = 1.0
        self.frequency_penalty = 0.0
        self.presence_penalty = 0.0
        self.logit_bias: dict | None = None
        self.enable_thinking = False
        self.seed: int | None = None
        self.last_errors: list[tuple[str, str]] = []

    # The session fields a client may set. An explicit list, not ``hasattr``: that also matched methods
    # (``update``, ``to_dict``) and internals (``id``, ``_explicit_sampling``), so one ``session.update``
    # could wedge the whole connection.
    UPDATABLE = frozenset(
        {
            "model",
            "modalities",
            "voice",
            "input_audio_format",
            "output_audio_format",
            "turn_detection",
            "input_audio_noise_reduction",
            "input_audio_transcription",
            "max_response_output_tokens",
            "temperature",
            "tools",
            "tool_choice",
            "instructions",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
            "logit_bias",
            "enable_thinking",
            "seed",
        }
    )
    _SAMPLING = (
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "frequency_penalty",
        "presence_penalty",
    )

    @staticmethod
    def _is_number(value, lo=None, hi=None) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if value != value or value in (float("inf"), float("-inf")):
            return False
        return (lo is None or value >= lo) and (hi is None or value <= hi)

    def _checked_turn_detection(self, value: dict):
        """The turn_detection dict with every field validated, or an error text. A field that is not
        the type the VAD does arithmetic with would raise on every later audio append."""
        td_type = value.get("type")
        if td_type is not None and td_type != "server_vad":
            return None, f"turn_detection.type {td_type!r} is not supported"
        out = dict(value)
        idle = out.get("idle_timeout_ms")
        if idle is not None and (
            isinstance(idle, bool) or not isinstance(idle, int) or idle <= 0
        ):
            del out["idle_timeout_ms"]
        if "threshold" in out and not self._is_number(out["threshold"], 0, 1):
            return None, "turn_detection.threshold must be a number in [0, 1]"
        for key in ("prefix_padding_ms", "silence_duration_ms", "barge_in_min_ms"):
            if key in out and not self._is_number(out[key], 0, 3_600_000):
                return None, f"turn_detection.{key} must be a non-negative number"
        for key in ("create_response", "interrupt_response"):
            if key in out and not isinstance(out[key], bool):
                return None, f"turn_detection.{key} must be a boolean"
        return out, None

    def _check(self, key: str, value):
        """``(value, error)`` for one field: the value to store, or why it is refused."""
        if key in ("input_audio_format", "output_audio_format"):
            if value not in self.SUPPORTED_AUDIO_FORMATS:
                return None, f"unsupported audio format {value!r}"
        elif key == "voice":
            if not _is_valid_realtime_voice(value):
                return None, f"unsupported voice {value!r}"
        elif key == "tool_choice":
            if not (value in ("auto", "none", "required") or isinstance(value, dict)):
                return None, "tool_choice must be auto, none, required or an object"
        elif key == "turn_detection":
            # null disables VAD; a dict is the server_vad config. Anything else (a bare string, a list)
            # stored verbatim made every later append raise.
            if value is not None and not isinstance(value, dict):
                return None, "turn_detection must be an object or null"
            if isinstance(value, dict):
                return self._checked_turn_detection(value)
        elif key == "input_audio_noise_reduction":
            from ..realtime_dsp import supported

            if value is not None and not (
                isinstance(value, dict) and supported(value.get("type"))
            ):
                return None, "unsupported input_audio_noise_reduction"
        elif key == "input_audio_transcription":
            if value is not None and not isinstance(value, dict):
                return None, "input_audio_transcription must be an object or null"
        elif key == "modalities":
            if (
                not isinstance(value, list)
                or not value
                or any(m not in ("text", "audio") for m in value)
            ):
                return None, "modalities must be a non-empty list of text / audio"
        elif key == "max_response_output_tokens":
            sentinel = object()
            coerced = _coerce_max_response_tokens(value, sentinel)
            if coerced is sentinel:
                return None, "max_response_output_tokens must be an integer or 'inf'"
            return coerced, None
        elif key in self._SAMPLING:
            if not self._is_number(value):
                return None, f"{key} must be a number"
        elif key == "tools":
            if not isinstance(value, list) or not all(
                isinstance(t, dict) for t in value
            ):
                return None, "tools must be a list of objects"
        elif key in ("instructions", "model"):
            if not isinstance(value, str):
                return None, f"{key} must be a string"
        elif key == "logit_bias":
            if value is not None and not isinstance(value, dict):
                return None, "logit_bias must be an object or null"
        elif key == "enable_thinking":
            if not isinstance(value, bool):
                return None, "enable_thinking must be a boolean"
        elif key == "seed":
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                return None, "seed must be an integer or null"
        return value, None

    def update(self, data: dict) -> list[str]:
        """Apply the valid fields of a partial update and return the changed names; each refused field is
        listed in ``self.last_errors`` as ``(field, reason)``. Unknown names are ignored."""
        changed = []
        self.last_errors = []
        if not isinstance(data, dict):
            self.last_errors.append(("session", "session must be an object"))
            return changed
        for key, value in data.items():
            if key not in self.UPDATABLE:
                continue
            value, error = self._check(key, value)
            if error is not None:
                self.last_errors.append((key, error))
                continue
            if key in self._SAMPLING:
                self._explicit_sampling.add(key)
            setattr(self, key, value)
            changed.append(key)
        return changed

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "object": "realtime.session",
            "model": self.model,
            "modalities": self.modalities,
            "voice": self.voice,
            "input_audio_format": self.input_audio_format,
            "output_audio_format": self.output_audio_format,
            "turn_detection": self.turn_detection,
            "input_audio_noise_reduction": self.input_audio_noise_reduction,
            "input_audio_transcription": self.input_audio_transcription,
            "max_response_output_tokens": self.max_response_output_tokens,
            "temperature": self.temperature,
            "tools": self.tools,
            "instructions": self.instructions,
        }


# ── Conversation model ──


class ConversationItem:
    """A single item in a realtime conversation."""

    def __init__(
        self,
        item_id: str,
        item_type: str,
        role: str | None = None,
        content: list[dict] | None = None,
        call_id: str | None = None,
        name: str | None = None,
        arguments: str | None = None,
        output: str | None = None,
    ):
        self.item_id = item_id
        self.item_type = item_type
        self.role = role
        self.content = content or []
        self.status = "incomplete"
        # function-call fields so tool calls + tool RESULTS survive in history.
        # function_call: name/arguments/call_id; function_call_output: call_id/output.
        self.call_id = call_id
        self.name = name
        self.arguments = arguments
        self.output = output

    def to_dict(self) -> dict:
        d = {"id": self.item_id, "type": self.item_type, "status": self.status}
        if self.role:
            d["role"] = self.role
        if self.content:
            d["content"] = self.content
        if self.call_id:
            d["call_id"] = self.call_id
        if self.name:
            d["name"] = self.name
        if self.arguments is not None:
            d["arguments"] = self.arguments
        if self.output is not None:
            d["output"] = self.output
        return d


class Conversation:
    """Tracks items in a single realtime conversation."""

    def __init__(self, conversation_id: str):
        self.conversation_id = conversation_id
        self.items: list[ConversationItem] = []

    def add_item(
        self, item: ConversationItem, previous_item_id: str | None = None
    ) -> None:
        # honor previous_item_id — insert AFTER the referenced item so
        # out-of-order client inserts land in the right chronological position
        # (the OpenAI Realtime spec semantics). Falls back to append when the ref
        # is missing/None.
        if previous_item_id:
            for idx, it in enumerate(self.items):
                if it.item_id == previous_item_id:
                    self.items.insert(idx + 1, item)
                    self._trim()
                    return
        self.items.append(item)
        self._trim()

    def _trim(self) -> None:
        # bound history to the most recent N items (FIFO eviction of the oldest)
        # so a conversation.item.create flood / long session can't grow memory or prompt
        # cost without limit. Mirrors the audio-buffer cap.
        _cap = _max_conversation_items()
        if len(self.items) > _cap:
            del self.items[: len(self.items) - _cap]

    def has_item(self, item_id: str) -> bool:
        return any(i.item_id == item_id for i in self.items)

    def get_item(self, item_id: str) -> ConversationItem | None:
        return next((i for i in self.items if i.item_id == item_id), None)


# ── Handler ──


# Client events the reader task runs the moment they arrive instead of queueing them behind audio processing.
_URGENT_EVENTS = frozenset({"response.cancel", "output_audio_buffer.clear"})


class RealtimeSession:
    """Handles a single realtime WebSocket connection."""

    # Audio chunk duration for streaming: 20ms at 24kHz, 16-bit mono = 960 bytes
    _AUDIO_CHUNK_BYTES = 960
    # Bytes that left the front of the input buffer so far (class default: sessions built without __init__).
    _audio_origin = 0

    # Engine/model preloaded at connect time (lazy-load handoff).
    _initial_engine: Any = None
    _initial_model: str | None = None

    # G.711 μ-law decoding table (8-bit → 16-bit linear PCM)
    _ULAW_TABLE: list[int] | None = None
    # G.711 A-law decoding table (8-bit → 16-bit linear PCM)
    _ALAW_TABLE: list[int] | None = None

    @classmethod
    def _get_ulaw_table(cls) -> list[int]:
        if cls._ULAW_TABLE is None:
            cls._ULAW_TABLE = cls._build_ulaw_table()
        return cls._ULAW_TABLE

    @classmethod
    def _get_alaw_table(cls) -> list[int]:
        if cls._ALAW_TABLE is None:
            cls._ALAW_TABLE = cls._build_alaw_table()
        return cls._ALAW_TABLE

    @staticmethod
    def _build_ulaw_table() -> list[int]:
        """Build μ-law to linear PCM decoding table (ITU-T G.711)."""
        table = [0] * 256
        for i in range(256):
            # Invert all bits (μ-law is transmitted complemented)
            val = ~i & 0xFF
            sign = (val & 0x80) >> 7
            exponent = (val >> 4) & 0x07
            mantissa = val & 0x0F
            linear = (mantissa << 3 | 0x84) << exponent
            linear -= 0x84
            # negate when the sign bit is SET (not clear). The old `if sign == 0`
            # inverted EVERY nonzero sample's polarity vs ITU-T G.711 — self-consistent
            # (encode+decode share the table, so loopback + the "37dB" self-test pass),
            # but garbled for any real telephony/SIP μ-law client (interop SNR ~-6 dB,
            # full-scale inversion). Verified 256/256 against ITU-T (audioop) after this flip.
            if sign:
                linear = -linear
            table[i] = max(-32768, min(32767, linear))
        return table

    @staticmethod
    def _build_alaw_table() -> list[int]:
        """Build A-law to linear PCM decoding table (ITU-T G.711)."""
        table = [0] * 256
        for i in range(256):
            val = i ^ 0x55  # A-law is XOR'd with 0x55
            sign = (val & 0x80) >> 7
            exponent = (val >> 4) & 0x07
            mantissa = val & 0x0F
            if exponent == 0:
                linear = (mantissa << 4) + 8
            else:
                # include the +8 half-step bias (0x108, not 0x100) so the decoded
                # value lands at the quantization-interval MIDPOINT per ITU-T G.711. The old
                # 0x100 left A-law ~6 dB below spec (error 8<<(exp-1), up to 512 at exp 7).
                # Verified 256/256 against ITU-T (audioop) after this fix.
                linear = (mantissa << 4 | 0x108) << (exponent - 1)
            if sign == 0:
                linear = -linear
            table[i] = max(-32768, min(32767, linear))
        return table

    def _decode_g711_ulaw(self, data: bytes) -> bytes:
        """Decode G.711 μ-law audio to 16-bit PCM."""
        import numpy as np

        table = np.asarray(self._get_ulaw_table(), dtype="<i2")
        return table[np.frombuffer(data, dtype=np.uint8)].tobytes()

    def _decode_g711_alaw(self, data: bytes) -> bytes:
        """Decode G.711 A-law audio to 16-bit PCM."""
        import numpy as np

        table = np.asarray(self._get_alaw_table(), dtype="<i2")
        return table[np.frombuffer(data, dtype=np.uint8)].tobytes()

    # ── G.711 ENCODE — output path was decode-only, so g711 clients ──
    # got raw 24 kHz PCM16 mislabeled as 8 kHz μ-law → garbage playback. Build the
    # encoder by INVERTING the decode table (nearest decoded value) so encode→decode
    # round-trips optimally against our own decoder (verifiable without audio playback).
    _ULAW_ENC: bytes | None = None
    _ALAW_ENC: bytes | None = None

    @classmethod
    def _build_encode_lut(cls, decode_table: list[int]) -> bytes:
        import numpy as np

        codes = np.array(sorted(range(256), key=lambda c: decode_table[c]))
        vals = np.array([decode_table[c] for c in codes])
        pcm = np.arange(-32768, 32768)
        j = np.searchsorted(vals, pcm, side="left")  # bisect_left
        hi = np.minimum(j, 255)
        lo = np.maximum(j - 1, 0)
        # nearest decoded value; a tie goes to the lower one. Past either end: that end.
        pick_hi = np.abs(vals[hi] - pcm) < np.abs(vals[lo] - pcm)
        best = np.where(
            j <= 0,
            codes[0],
            np.where(j >= 256, codes[255], np.where(pick_hi, codes[hi], codes[lo])),
        )
        lut = np.empty(65536, dtype=np.uint8)
        lut[pcm & 0xFFFF] = best
        return lut.tobytes()

    @classmethod
    def _get_ulaw_encode_lut(cls) -> bytes:
        if cls._ULAW_ENC is None:
            cls._ULAW_ENC = cls._build_encode_lut(cls._get_ulaw_table())
        return cls._ULAW_ENC

    @classmethod
    def _get_alaw_encode_lut(cls) -> bytes:
        if cls._ALAW_ENC is None:
            cls._ALAW_ENC = cls._build_encode_lut(cls._get_alaw_table())
        return cls._ALAW_ENC

    @staticmethod
    def _resample_24k_to_8k(pcm16: bytes) -> tuple[bytes, bytes]:
        """24 kHz → 8 kHz PCM16: box-filter (average each group of 3) + decimate by 3.
        The averaging is a crude anti-alias so content >4 kHz doesn't fold back.

        Returns (resampled_pcm8k, leftover_pcm16) where leftover is the
        up-to-2 trailing samples that didn't fill a group of 3. The caller carries
        the leftover into the next chunk so resampling per streaming chunk no
        longer drops boundary samples or resets the decimation phase (which caused
        cumulative shortening + periodic clicks for g711 streaming clients)."""
        import numpy as np

        n = len(pcm16) // 2
        if n < 3:
            return b"", pcm16[: n * 2]
        groups = n // 3
        consumed = groups * 3
        s = np.frombuffer(pcm16, dtype="<i2", count=consumed).astype(np.int32)
        out = s.reshape(groups, 3).sum(axis=1) // 3  # floor division, like int //
        leftover = pcm16[consumed * 2 : n * 2]
        return out.astype("<i2").tobytes(), leftover

    def _resample_pcm16_linear(
        self, pcm16: bytes, from_rate: int, to_rate: int, state_attr: str
    ) -> bytes:
        """Streaming linear-interpolation resampler with carried state.

        Used when the TTS engine's native rate ≠ the realtime output target. Carries
        (last_input_sample, fractional_position) across chunks so per-chunk resampling
        doesn't drop boundary samples or reset phase. Linear interp (no anti-alias) is
        fine for speech; the 24 kHz→8 kHz g711 path keeps its dedicated box filter."""
        if from_rate == to_rate or not pcm16:
            return pcm16
        import numpy as np

        n = len(pcm16) // 2
        if n == 0:
            return b""
        samples = np.frombuffer(pcm16, dtype="<i2", count=n).astype(np.int64)
        st = getattr(self, state_attr, None)
        last, pos = st if st is not None else (int(samples[0]), 0.0)
        # prepend carried sample so interp spans the boundary
        buf = np.concatenate((np.array([last], dtype=np.int64), samples))
        step = from_rate / to_rate  # input samples consumed per output sample
        last_idx = len(buf) - 1
        # The input position of output k is pos + step + step + ... (accumulated, not
        # k * step) so the output is bit-identical to the former per-sample loop; cumsum
        # adds strictly in order. One extra position is the carried state.
        m = int(max(0.0, last_idx - pos) / step) + 3
        steps = np.full(m, step)
        steps[0] = pos
        positions = np.cumsum(steps)
        count = int(np.searchsorted(positions, last_idx, side="left"))
        i = float(positions[count])
        setattr(self, state_attr, (int(buf[-1]), i - last_idx))
        if count == 0:
            return b""
        idx = positions[:count].astype(np.int64)
        frac = positions[:count] - idx
        out = (buf[idx] * (1.0 - frac) + buf[idx + 1] * frac).astype(np.int64)
        return cast(bytes, out.astype("<i2").tobytes())

    def _encode_output_audio(
        self, pcm16: bytes, in_rate: int = 24000, fmt: str | None = None
    ) -> tuple[bytes, int]:
        """Convert engine PCM16 (at ``in_rate``) to the negotiated output_audio_format.

        The engine PCM is at the TTS model's REAL sample rate (e.g. dia=44.1 kHz),
        which the caller now passes in. The old code assumed 24 kHz unconditionally, so a
        non-24 kHz model played at the wrong pitch/speed (pcm16 mislabeled; g711 decimated by
        the wrong factor). Resample to the format's target (24 kHz pcm16 / 8 kHz g711) from
        the real rate. The default 24 kHz path is unchanged (passthrough / box filter).

        ``fmt`` lets a per-response output_audio_format override win over the session
        default (snapshotted at response-create time). Reading self.session live here silently
        dropped that override (session pcm16 + response.create g711_ulaw → encoded as pcm16).

        Returns (encoded_bytes, chunk_size_for_20ms)."""
        fmt = fmt or self.session.output_audio_format
        if fmt == "g711_ulaw" or fmt == "g711_alaw":
            if in_rate == 24000:
                # prepend the carried remainder so the 3-sample decimation window
                # is continuous across streaming chunks (the dedicated anti-aliased path).
                pcm = getattr(self, "_g711_resample_remainder", b"") + pcm16
                pcm8k, self._g711_resample_remainder = self._resample_24k_to_8k(pcm)
            else:
                # Non-24k engine: general streaming resample real_rate → 8 kHz.
                pcm8k = self._resample_pcm16_linear(
                    pcm16, in_rate, 8000, "_g711_lin_state"
                )
            import numpy as np

            n = len(pcm8k) // 2
            enc = np.frombuffer(
                self._get_ulaw_encode_lut()
                if fmt == "g711_ulaw"
                else self._get_alaw_encode_lut(),
                dtype=np.uint8,
            )
            # the LUT is indexed by the sample's 16-bit two's-complement value
            out = enc[np.frombuffer(pcm8k, dtype="<u2", count=n)].tobytes()
            return out, 160  # 20 ms @ 8 kHz, 1 byte/sample
        # pcm16 output: the OpenAI Realtime contract is 24 kHz — resample if the engine isn't.
        pcm24 = (
            pcm16
            if in_rate == 24000
            else self._resample_pcm16_linear(pcm16, in_rate, 24000, "_pcm16_lin_state")
        )
        return pcm24, self._AUDIO_CHUNK_BYTES

    def __init__(self, ws: WebSocket, dialect: str = "beta"):
        self.ws = ws
        self._secret_kind = "realtime"
        # The stored key this session runs as (directly or through a secret it minted):
        # each response is admitted against its quotas and counted to it, like a request.
        self._key_id: str | None = None
        self._last_usage = (0, 0)
        # "ga": OpenAI Realtime GA schema (openai SDK client.realtime); "beta":
        # the flat schema (OpenAI-Beta: realtime=v1, and the legacy /realtime path).
        self.dialect = dialect
        self.session = SessionConfig()
        self.conversation = Conversation(f"conv_{uuid.uuid4().hex[:16]}")
        self._active_response: asyncio.Task | None = None
        self._cancel_event: asyncio.Event | None = None
        self._audio_buffer = bytearray()
        # Bytes that left the front of the input buffer since the session began: the buffer's first byte sits at
        # this offset of the session's audio timeline (speech_started / speech_stopped report ms on that timeline).
        self._audio_origin = 0
        # Native-omni speech-in: (pcm16_bytes, sample_rate) of the last committed
        # user audio, stashed so the omni response can use it directly. None when
        # absent/consumed. Only populated when the omni realtime path is enabled.
        self._last_user_audio: tuple[bytes, int] | None = None
        # per-response leftover for the continuous 24k→8k g711 resampler.
        self._g711_resample_remainder = b""
        # VAD state
        self._vad_speaking = False
        self._vad_silence_bytes: int = (
            0  # silence window in AUDIO bytes, not wall-clock
        )
        self._vad_speech_start_offset: int = 0
        # Barge-in debounce: accumulated speech (audio bytes) since the utterance
        # started, and whether the barge-in cancel already fired for it. We interrupt
        # an active response only after SUSTAINED speech (barge_in_min_ms) so a single
        # noise blip / cough that crosses threshold for one window can't kill a reply.
        self._vad_speech_bytes: int = 0
        self._barge_in_fired: bool = False
        # Silero VAD streaming state (only used when YUNSHU_REALTIME_VAD=silero):
        # LSTM/context state + a leftover buffer of resampled-16k float32 samples
        # not yet forming a full Silero window. Reset on buffer clear/commit.
        self._silero_state = None
        self._silero_leftover = None  # np.ndarray | None
        # Track whether the active response includes audio modality
        self._active_modalities: list[str] = []
        # (self-audit): lifecycle bookkeeping for the active response.
        # _response_item_open — an output item was announced (output_item.added) but
        # not yet closed (output_item.done); cancel/error paths must close it.
        # _response_done_emitted — the generation task already sent a terminal
        # response.done (happy/OOM/error). The cancel handler reads this AFTER
        # awaiting the task to avoid emitting a SECOND response.done when the task
        # finished naturally in the same scheduling window as a cancel/barge-in.
        self._response_item_open: bool = False
        self._response_done_emitted: bool = False

    # Per-response / idle bookkeeping defaults (class level: a session built without
    # __init__ in tests, or before its first response, sees them too).
    _resp_audio: bool = (
        False  # active response speaks: content parts carry the audio shape
    )
    _resp_audio_bytes: int = 0  # encoded audio sent for the active response
    _obuf_started: bool = False  # output_audio_buffer.started sent
    _obuf_cleared: bool = False  # the audio was cut (cancel / barge-in / clear)
    # Text generated so far for the active response (and whether it is out-of-band):
    # a cancel / barge-in keeps it as an incomplete assistant item.
    _lane: asyncio.Task | None = None  # tail of the ordered commit lane
    _audio_done_for: str | None = None  # response whose response.audio.done went out
    _partial_text: str = ""
    # id of the user item the utterance in progress becomes (VAD events, committed, item)
    _pending_user_item_id: str | None = None
    _partial_oob: bool = False
    _idle_task: asyncio.Task | None = None
    _denoiser = None
    _denoiser_key: tuple | None = None
    _recent_requests: list[float] | None = None

    def _content_part(self, text: str) -> dict:
        """A content_part for the active response: audio replies carry the transcript."""
        if self._resp_audio:
            return {"type": "audio", "transcript": text}
        return {"type": "text", "text": text}

    async def send_event(self, event: dict) -> None:
        await self._send_wire(event)
        await self._observe(event)

    async def _observe(self, event: dict) -> None:
        """Session bookkeeping driven by what was just sent: rate limits, the output audio
        buffer lifecycle and the idle timeout. Never raises."""
        t = event.get("type")
        try:
            if t == "response.created":
                resp = event.get("response") or {}
                self._resp_audio = "audio" in (resp.get("modalities") or [])
                self._resp_audio_bytes = 0
                self._obuf_started = False
                self._obuf_cleared = False
                self._cancel_idle_timer()
                await self._send_wire(self._rate_limits_event())
            elif t == "response.audio.delta":
                self._resp_audio_bytes += len(event.get("delta") or "") * 3 // 4
                if self.dialect == "ga" and not self._obuf_started:
                    self._obuf_started = True
                    await self._send_wire(
                        _event(
                            "output_audio_buffer.started",
                            response_id=event.get("response_id"),
                        )
                    )
            elif t == "response.audio.done":
                if self.dialect == "ga" and self._obuf_started:
                    self._obuf_started = False
                    await self._send_wire(
                        _event(
                            "output_audio_buffer.cleared"
                            if self._obuf_cleared
                            else "output_audio_buffer.stopped",
                            response_id=event.get("response_id"),
                        )
                    )
            elif t == "response.done":
                status = (event.get("response") or {}).get("status")
                if status == "completed":
                    self._arm_idle_timer()
        except Exception:  # noqa: BLE001
            logger.debug("realtime bookkeeping failed for %s", t, exc_info=True)

    async def _admit_key(self) -> bool:
        """Admit one response against the session key's quotas (holding its concurrency
        slot until ``_settle_key``); on refusal send the error event and return False."""
        if not self._key_id:
            return True
        from ..security import key_store
        from ..security.principal import AuthFailureError, QuotaExceededError

        store = key_store.get_store()
        try:
            store.admit(store.principal_by_id(self._key_id))
        except QuotaExceededError as exc:
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "type": "invalid_request_error",
                        "code": f"{exc.which}_exceeded",
                        "message": str(exc),
                    },
                )
            )
            return False
        except AuthFailureError as exc:
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "type": "invalid_request_error",
                        "code": "invalid_api_key",
                        "message": str(exc),
                    },
                )
            )
            return False
        return True

    def _settle_key(self) -> None:
        from ..security import key_store

        store = key_store.get_store()
        store.release(self._key_id)
        store.account(self._key_id, *self._last_usage)

    def _rate_limits_event(self) -> dict:
        """``rate_limits.updated``: a local server has no quota, so the limits are the
        configured requests-per-minute (``YUNSHU_RATE_LIMIT_RPM``, 0 = unlimited) and the
        model's context window for tokens."""
        now = time.monotonic()
        recent = [x for x in (self._recent_requests or []) if now - x < 60.0]
        recent.append(now)
        self._recent_requests = recent
        rpm = int(settings.get("YUNSHU_RATE_LIMIT_RPM") or 0)
        unlimited = 2**31 - 1
        ctx = None
        try:
            from ..streaming import get_max_context_window

            ctx = get_max_context_window(self.session.model, self._resolve_engine())
        except Exception:  # noqa: BLE001
            ctx = None
        if rpm > 0:
            reset = max(0.0, 60.0 - (now - recent[0]))
            requests = {
                "name": "requests",
                "limit": rpm,
                "remaining": max(0, rpm - len(recent)),
                "reset_seconds": round(reset, 3),
            }
        else:
            requests = {
                "name": "requests",
                "limit": unlimited,
                "remaining": unlimited,
                "reset_seconds": 0.0,
            }
        tokens = {
            "name": "tokens",
            "limit": int(ctx) if ctx else unlimited,
            "remaining": int(ctx) if ctx else unlimited,
            "reset_seconds": 0.0,
        }
        return _event("rate_limits.updated", rate_limits=[requests, tokens])

    # ── idle timeout (turn_detection.idle_timeout_ms) ──

    def _cancel_idle_timer(self) -> None:
        task = self._idle_task
        # Never the running task: when the idle timer itself starts the response, cancelling
        # it here would abort that response at its next suspension.
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
        self._idle_task = None

    def _arm_idle_timer(self) -> None:
        """After a completed response: idle_timeout_ms past the end of its audio playback
        without user speech, the server answers by itself (OpenAI ``idle_timeout_ms``)."""
        td = self.session.turn_detection
        idle = td.get("idle_timeout_ms") if isinstance(td, dict) else None
        if not idle or td.get("type") != "server_vad":
            return
        self._cancel_idle_timer()
        fmt = self.session.output_audio_format
        bytes_per_ms = 8 if "g711" in str(fmt) else 48
        playback_s = self._resp_audio_bytes / bytes_per_ms / 1000.0
        self._idle_task = asyncio.create_task(
            self._idle_timeout_run(playback_s + idle / 1000.0)
        )

    async def _idle_timeout_run(self, delay_s: float) -> None:
        try:
            await asyncio.sleep(delay_s)
        except asyncio.CancelledError:
            return
        if self._vad_speaking or (
            self._active_response is not None and not self._active_response.done()
        ):
            return
        td = self.session.turn_detection
        if not (isinstance(td, dict) and td.get("type") == "server_vad"):
            return
        bytes_per_ms = 16 if "g711" in str(self.session.input_audio_format) else 48
        pos_ms = len(self._audio_buffer) // bytes_per_ms
        item_id = f"item_{uuid.uuid4().hex[:24]}"
        prev = self.conversation.items[-1].item_id if self.conversation.items else None
        await self.send_event(
            _event(
                "input_audio_buffer.timeout_triggered",
                item_id=item_id,
                audio_start_ms=pos_ms,
                audio_end_ms=pos_ms,
            )
        )
        # the empty buffer is committed as a silent user turn, then the model answers
        item = ConversationItem(
            item_id=item_id,
            item_type="message",
            role="user",
            content=[{"type": "input_audio", "transcript": ""}],
        )
        item.status = "completed"
        self.conversation.add_item(item)
        await self.send_event(
            _event(
                RealtimeEvent.INPUT_AUDIO_BUFFER_COMMITTED,
                previous_item_id=prev,
                item_id=item_id,
            )
        )
        await self.send_event(
            _event(
                "conversation.item.created",
                previous_item_id=prev,
                item=item.to_dict(),
            )
        )
        await self._handle_response_create({"type": "response.create", "response": {}})

    async def _send_wire(self, event: dict) -> None:
        try:
            if self.dialect == "ga":
                for ev in realtime_ga.to_ga(event, self._secret_kind):
                    await self.ws.send_json(ev)
            else:
                await self.ws.send_json(event)
        except Exception as e:
            logger.warning(f"Failed to send realtime event: {e}")

    # Lock to prevent interleaving of cancel-done events and new response events
    _send_lock: asyncio.Lock | None = None

    async def _locked_send_event(self, event: dict) -> None:
        """Send an event under the send lock to preserve ordering."""
        if self._send_lock is None:
            self._send_lock = asyncio.Lock()
        async with self._send_lock:
            await self.send_event(event)

    async def run(self) -> None:
        """Main event loop for the WebSocket session."""
        # Send session.created
        await self.send_event(
            _event(
                RealtimeEvent.SESSION_CREATED,
                session=self.session.to_dict(),
            )
        )

        # Send conversation.created
        await self.send_event(
            _event(
                RealtimeEvent.CONVERSATION_CREATED,
                conversation={"id": self.conversation.conversation_id, "items": []},
            )
        )

        # Warn if no engine is available — prevents silent failures on response.create
        if self._resolve_engine() is None:
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": "No inference engine is loaded. Requests will fail until a model is loaded.",
                        "type": "server_error",
                    },
                )
            )

        # R8: frames are read by their own task and handled in arrival order by this one. Handling can wait on
        # the single MLX thread (Silero VAD scoring, ASR), and a response.cancel / buffer clear behind it must not
        # wait for that: the reader runs those urgent events the moment they arrive, as long as nothing but audio
        # appends is ahead of them (a response.create followed by a response.cancel keeps its order).
        inbox: asyncio.Queue = asyncio.Queue(maxsize=4096)
        ahead = {"other": 0}  # queued or running events that are not audio appends

        async def read_frames() -> None:
            try:
                while True:
                    try:
                        raw = await self.ws.receive_text()
                    except KeyError:  # a binary frame: Starlette has no "text" in it
                        await self._client_error(
                            "Binary frames are not supported; send JSON text events"
                        )
                        continue
                    try:
                        event = json.loads(raw)
                    except (json.JSONDecodeError, TypeError):
                        await self._client_error("Invalid JSON")
                        continue
                    if not isinstance(event, dict):
                        await self._client_error("Events must be JSON objects")
                        continue
                    kind = event.get("type")
                    if kind in _URGENT_EVENTS and ahead["other"] == 0:
                        await self._handle_one(event)
                        continue
                    if kind != "input_audio_buffer.append":
                        ahead["other"] += 1
                    await inbox.put(event)
            except BaseException as exc:  # noqa: BLE001 - handed to the handler loop below
                await inbox.put(exc)

        reader = asyncio.create_task(read_frames())
        try:
            while True:
                event = await inbox.get()
                if isinstance(event, BaseException):
                    raise event
                try:
                    await self._handle_one(event)
                finally:
                    if event.get("type") != "input_audio_buffer.append":
                        ahead["other"] -= 1
        except WebSocketDisconnect:
            logger.info("Realtime client disconnected")
            # Signal cancellation immediately so GPU work stops promptly
            if self._cancel_event is not None:
                self._cancel_event.set()
        except Exception as e:
            logger.error(f"Realtime session error: {e}", exc_info=True)
        finally:
            reader.cancel()
            self._cancel_idle_timer()
            # Cancel any active generation
            if self._cancel_event is not None:
                self._cancel_event.set()
            if self._active_response and not self._active_response.done():
                self._active_response.cancel()
                # Give the cancelled task a chance to run its finally block
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.shield(self._active_response)
            lane_tasks = list(self.__dict__.get("_lane_tasks", ()))
            for lane_task in lane_tasks:
                lane_task.cancel()
            if lane_tasks:
                await asyncio.gather(*lane_tasks, return_exceptions=True)
            # Release all session state to free memory on disconnect
            self._audio_buffer = bytearray()
            self.conversation.items.clear()
            self.session.tools = []
            self._active_response = None
            self._active_modalities = []
            self._cancel_event = None
            self._send_lock = None
            # Explicitly close the WebSocket to prevent connection leaks
            with contextlib.suppress(Exception):
                await self.ws.close()

    async def _handle_one(self, event: dict) -> None:
        try:
            await self._handle_event(event)
        except (WebSocketDisconnect, asyncio.CancelledError):
            raise
        except Exception:  # noqa: BLE001 - one bad event must not end the session
            logger.error("Realtime event failed", exc_info=True)
            await self._client_error("Internal server error", kind="server_error")

    async def _client_error(
        self, message: str, *, kind: str = "invalid_request_error", **extra
    ) -> None:
        await self.send_event(
            _event(
                RealtimeEvent.ERROR, error={"message": message, "type": kind, **extra}
            )
        )

    async def _handle_event(self, event: dict) -> None:
        """Dispatch incoming events to handlers."""
        event_type = event.get("type", "")
        sess = event.get("session")
        # A transcription-only session (OpenAI: ``?intent=transcription``, a transcription client
        # secret, ``session.update`` with ``session.type == "transcription"``, or the beta
        # ``transcription_session.update``) transcribes committed audio and never answers. The type is
        # fixed once set, and a refused update does not change it.
        wants_transcription = event_type == "transcription_session.update" or (
            event_type == "session.update"
            and isinstance(sess, dict)
            and sess.get("type") == "transcription"
        )
        wants_realtime = (
            event_type == "session.update"
            and isinstance(sess, dict)
            and sess.get("type") == "realtime"
        )
        if wants_realtime and self._secret_kind == "transcription":
            await self._client_error(
                "A transcription session cannot become a realtime session",
                code="session_type_immutable",
                param="session.type",
            )
            return
        if event_type == "transcription_session.update":
            previous, self._secret_kind = self._secret_kind, "transcription"
            if not await self._handle_session_update(
                {**event, "type": "session.update"},
                updated_type="transcription_session.updated",
            ):
                self._secret_kind = previous
            return
        if self.dialect == "ga":
            event = realtime_ga.from_ga(event)
        event_type = event.get("type", "")
        if wants_transcription and event_type == "session.update":
            await self._dispatch(
                RealtimeSession._handle_transcription_type_update, event, event_type
            )
            return
        handler = _EVENT_HANDLERS.get(event_type)
        if handler is None:
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": f"Unknown event type: {event_type}",
                        "type": "invalid_request_error",
                    },
                )
            )
            return
        # A commit transcribes (seconds on a large ASR model): it runs in the ordered lane
        # so the receive loop keeps draining audio, response.cancel and the WebRTC queue.
        # Events that read the conversation the commit is about to extend wait behind it.
        if event_type == "input_audio_buffer.commit" or (
            event_type in _AFTER_COMMIT_EVENTS and self._lane_busy()
        ):
            if event_type == "input_audio_buffer.commit":
                event = {**event, "_snapshot": self._take_commit_snapshot()}
            self._lane_run(self._dispatch(handler, event, event_type))
            return
        await self._dispatch(handler, event, event_type)

    def _lane_busy(self) -> bool:
        return self._lane is not None and not self._lane.done()

    def _lane_run(self, coro) -> asyncio.Task:
        """Run ``coro`` after everything already in the lane (arrival order preserved),
        without blocking the caller."""
        prev = self._lane

        async def _after_prev():
            if prev is not None and not prev.done():
                await asyncio.wait({prev})  # no cancel/exception propagation from prev
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Realtime lane error: {e}", exc_info=True)

        task = asyncio.create_task(_after_prev())
        self._lane = task
        tasks = self.__dict__.setdefault("_lane_tasks", set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return task

    async def _dispatch(self, handler, event: dict, event_type: str) -> None:
        try:
            await handler(self, event)
        except Exception as e:
            logger.error(f"Handler error for {event_type}: {e}", exc_info=True)
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={"message": "Internal server error", "type": "server_error"},
                )
            )

    async def _handle_transcription_type_update(self, event: dict) -> None:
        # The session.updated this sends is already shaped as a transcription session; a refused update gives it back.
        previous, self._secret_kind = self._secret_kind, "transcription"
        if not await self._handle_session_update(event):
            self._secret_kind = previous

    async def _handle_session_update(
        self, event: dict, updated_type: str = RealtimeEvent.SESSION_UPDATED
    ) -> bool:
        """Handle session.update — modify session configuration.

        Supports updating turn_detection configuration for VAD control.
        The turn_detection dict can contain:
          - type: "server_vad" or null (disable VAD)
          - threshold: float in [0.0, 1.0] — RMS energy threshold for speech detection
          - prefix_padding_ms: int — padding before speech start
          - silence_duration_ms: int — silence duration before speech_stopped
        """
        session_data = event.get("session", {})
        self.session.update(session_data)
        for field, reason in self.session.last_errors:
            await self._client_error(
                f"Invalid session.{field}: {reason}",
                code="invalid_value",
                param=f"session.{field}",
            )
        await self.send_event(
            _event(
                updated_type,
                session=self.session.to_dict(),
            )
        )
        return not self.session.last_errors

    async def _handle_conversation_item_create(self, event: dict) -> None:
        """Handle conversation.item.create — add a message to conversation."""
        item_data = event.get("item")
        if not isinstance(item_data, dict):
            await self._client_error(
                "item must be an object",
                code="missing_required_parameter",
                param="item",
            )
            return
        item_id = item_data.get("id") or f"item_{uuid.uuid4().hex[:24]}"
        if not isinstance(item_id, str) or len(item_id) > 64:
            await self._client_error(
                "item.id must be a string of at most 64 characters", param="item.id"
            )
            return
        # reject a client-supplied id that already exists. Otherwise both
        # copies live in the list but get_item/delete/truncate all resolve to the
        # FIRST → the second is unreachable/un-deletable and silently duplicates
        # into the prompt history.
        if self.conversation.has_item(item_id):
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": f"Item id '{item_id}' already exists",
                        "type": "invalid_request_error",
                    },
                )
            )
            return
        # bound a single item's content size. content is taken verbatim into the
        # prompt history, so an arbitrarily large client item is a memory / prompt-cost DoS
        # vector (sibling of the audio cap). Cap the serialized content bytes.
        _content = item_data.get("content", [])
        try:
            _csize = len(str(_content))
        except Exception:
            _csize = 0
        if _csize > _max_input_audio_bytes():
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": "Item content exceeds the maximum allowed size",
                        "type": "invalid_request_error",
                    },
                )
            )
            return
        item = ConversationItem(
            item_id=item_id,
            item_type=item_data.get("type", "message"),
            role=item_data.get("role"),
            content=item_data.get("content", []),
            call_id=item_data.get("call_id"),
            name=item_data.get("name"),
            arguments=item_data.get("arguments"),
            output=item_data.get("output"),
        )
        item.status = "completed"
        # previous_item_id may be on the event or inside the item object.
        _prev_id = event.get("previous_item_id") or item_data.get("previous_item_id")
        self.conversation.add_item(item, previous_item_id=_prev_id)
        await self.send_event(
            _event(
                "conversation.item.created",
                previous_item_id=_prev_id,
                item=item.to_dict(),
            )
        )

    async def _handle_conversation_item_delete(self, event: dict) -> None:
        """Handle conversation.item.delete — remove an item from conversation.

        Removes the item with the specified item_id from the conversation.
        Sends conversation.item.deleted confirmation event.
        """
        item_id = event.get("item_id", "")
        if not item_id:
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": "Missing item_id",
                        "type": "invalid_request_error",
                    },
                )
            )
            return

        _resp = self._active_response
        if (
            _resp is not None
            and not _resp.done()
            and item_id == getattr(_resp, "_item_id", None)
        ):
            await self._client_error(
                "The item of the response being generated cannot be deleted",
                param="item_id",
            )
            return
        # Find and remove the item
        removed = False
        for i, item in enumerate(self.conversation.items):
            if item.item_id == item_id:
                self.conversation.items.pop(i)
                removed = True
                break

        if removed:
            await self.send_event(
                _event(
                    "conversation.item.deleted",
                    item_id=item_id,
                )
            )
        else:
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": f"Item {item_id} not found",
                        "type": "invalid_request_error",
                    },
                )
            )

    async def _handle_conversation_item_truncate(self, event: dict) -> None:
        """Handle conversation.item.truncate (formerly an 'unknown event' error).

        After a barge-in, the client tells the server how much of an assistant audio item the
        user actually heard. Truncate the item's audio content (and proportionally its
        transcript) at audio_end_ms so future turns are conditioned on what was really heard,
        then confirm with conversation.item.truncated.
        """
        item_id = event.get("item_id", "")
        content_index = event.get("content_index", 0)
        audio_end_ms = event.get("audio_end_ms", 0)
        if (
            isinstance(audio_end_ms, bool)
            or not isinstance(audio_end_ms, (int, float))
            or audio_end_ms < 0
            or isinstance(content_index, bool)
            or not isinstance(content_index, int)
            or content_index < 0
        ):
            await self._client_error(
                "audio_end_ms and content_index must be non-negative numbers",
                param="audio_end_ms",
            )
            return
        if not item_id:
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": "Missing item_id",
                        "type": "invalid_request_error",
                    },
                )
            )
            return
        target = next(
            (it for it in self.conversation.items if it.item_id == item_id), None
        )
        if target is None:
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": f"Item {item_id} not found",
                        "type": "invalid_request_error",
                    },
                )
            )
            return
        if target.role != "assistant" or target.item_type != "message":
            await self._client_error(
                "Only an assistant message item can be truncated", param="item_id"
            )
            return
        # Best-effort transcript truncation proportional to audio_end_ms when we know the
        # item's audio duration; otherwise leave the text and just record the truncation.
        try:
            # Per the protocol, truncate ONLY the content part at content_index — not
            # every audio part. Walk audio/input_audio parts in order and act on the
            # content_index-th one.
            _audio_seen = -1
            for c in target.content or []:
                if isinstance(c, dict) and c.get("type") in ("audio", "input_audio"):
                    _audio_seen += 1
                    if _audio_seen != content_index:
                        continue
                    _dur = c.get("duration_ms")
                    _tr = c.get("transcript")
                    if (
                        _tr
                        and isinstance(_dur, (int, float))
                        and _dur > 0
                        and audio_end_ms < _dur
                    ):
                        _keep = max(0, int(len(_tr) * (audio_end_ms / _dur)))
                        c["transcript"] = _tr[:_keep]
                    c["audio_end_ms"] = audio_end_ms
                    break
        except Exception:
            logger.debug("item truncate transcript adjust failed", exc_info=True)
        await self.send_event(
            _event(
                "conversation.item.truncated",
                item_id=item_id,
                content_index=content_index,
                audio_end_ms=audio_end_ms,
            )
        )

    async def _handle_response_create(self, event: dict) -> None:
        """Handle response.create — trigger model generation.

        Supports modalities filter in the response config:
        - ["text"]: text-only response (no audio synthesis)
        - ["audio"]: audio-only response (text used internally but not streamed)
        - ["text", "audio"]: both text deltas and audio chunks
        If modalities is not specified, uses session-level modalities.
        """
        if self._secret_kind == "transcription":
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "type": "invalid_request_error",
                        "code": "transcription_only",
                        "message": "Transcription client secrets cannot create responses.",
                    },
                )
            )
            return

        if self._active_response and not self._active_response.done():
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": "Response already in progress",
                        "type": "server_error",
                    },
                )
            )
            return

        response_config = event.get("response", {})
        if "input" in response_config and not isinstance(
            response_config["input"], list
        ):
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": "response.input must be an array of conversation items",
                        "type": "invalid_request_error",
                        "code": "invalid_type",
                        "param": "response.input",
                    },
                )
            )
            return
        if not await self._admit_key():
            return
        response_id = f"resp_{uuid.uuid4().hex[:16]}"
        item_id = f"item_{uuid.uuid4().hex[:24]}"
        self._cancel_idle_timer()

        modalities = response_config.get("modalities", self.session.modalities)

        # Validate modalities
        valid_modalities = {"text", "audio"}
        if not isinstance(modalities, list):
            modalities = self.session.modalities
        modalities = [m for m in modalities if m in valid_modalities]
        if not modalities:
            modalities = ["text"]

        # before the try: the failure path settles the slot with this response's usage (none yet),
        # not the previous response's, which was already accounted
        self._last_usage = (0, 0)
        try:
            await self.send_event(
                _event(
                    RealtimeEvent.RESPONSE_CREATED,
                    response={
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "in_progress",
                        "modalities": modalities,
                    },
                )
            )
        except BaseException:
            # the done-callback that settles the slot does not exist yet
            if self._key_id:
                self._settle_key()
            raise

        # fresh response -> no terminal response.done yet. Reset here, not only in the
        # task body: a response.cancel handled before the task's first step must not see
        # the previous response's flag and skip its own response.done.
        self._response_done_emitted = False
        self._active_response = asyncio.create_task(
            self._generate_response(response_id, item_id, modalities, response_config)
        )
        if self._key_id:
            self._active_response.add_done_callback(lambda _t: self._settle_key())
        self._active_response._response_id = response_id
        self._active_response._item_id = item_id
        self._active_modalities = modalities

    def _parse_tool_calls(self, text: str, tools) -> tuple[list, str]:
        """Tool calls in the session model's formats (objects with ``name`` /
        ``arguments``) and the text without their markup."""
        from types import SimpleNamespace

        from yunshu_engine.tool_format import parse_tool_output, tool_formats

        try:
            engine = self._resolve_engine()
        except Exception:
            engine = None
        calls, visible = parse_tool_output(text, tool_formats(engine), tools)
        return [SimpleNamespace(**c) for c in calls], visible.strip()

    def _extract_visible_and_tool_calls(
        self,
        full_text: str,
        snap_tools: list[dict],
        snap_tool_choice: str | dict,
        snap_model: str | None,
        oob: bool,
    ) -> tuple[list[ConversationItem], str]:
        """Strip reasoning/tool markup from a completed generation and build the
        function_call items for any tool calls it contains. Returns
        ``(fc_items, visible_text)``.

        Shared by the cascade (``_generate_response``) and the native-omni
        (``_generate_response_omni``) paths so both emit tool calls identically.
        ``visible_text`` is what gets stored as the transcript / spoken / fed into
        the next turn's prompt — with ``<think>`` chains and ``<tool_call>`` markup
        removed so neither leaks. Each function_call item gets a fresh call_id and
        is persisted to history unless ``oob`` (conversation="none")."""
        tool_calls = None
        visible_text = full_text
        # the streaming path never separates reasoning, so an enable_thinking turn
        # would otherwise replay the whole <think>…</think> chain into the next
        # prompt (and TTS it). Strip it from the stored transcript (no-op without
        # markup).
        if "<think" in full_text:
            from ..streaming import extract_thinking

            try:
                _, visible_text = extract_thinking(full_text, snap_model)
            except Exception:
                visible_text = full_text
        # honor tool_choice="none" — the client explicitly wants a plain-text turn,
        # so do NOT parse/emit tool calls even when tools are present.
        # "auto"/"required"/a named-function dict keep parsing (post-gen
        # "required"/named forcing isn't feasible here — it stays prompt-advised).
        if snap_tools:
            # The visible transcript never carries tool-call markup (it would
            # leak into the next turn's prompt, duplicate the call, and be
            # spoken). tool_choice="none" drops the calls themselves.
            calls, visible_text = self._parse_tool_calls(visible_text, snap_tools)
            if snap_tool_choice != "none" and calls:
                tool_calls = calls

        # persist each tool call as a function_call item so it's in history WITH its
        # call_id. The client returns a function_call_output carrying the same
        # call_id; _build_messages then pairs the assistant tool_call with the tool
        # result for the next turn.
        fc_items: list[ConversationItem] = []
        if tool_calls:
            for tc in tool_calls:
                fc_item = ConversationItem(
                    item_id=f"item_{uuid.uuid4().hex[:24]}",
                    item_type="function_call",
                    call_id=f"call_{uuid.uuid4().hex[:8]}",
                    name=tc.name,
                    arguments=tc.arguments,
                )
                fc_item.status = "completed"
                # out-of-band (conversation="none") tool calls are still streamed to
                # the client (via the output_item events) but NOT persisted.
                if not oob:
                    self.conversation.add_item(fc_item)
                fc_items.append(fc_item)
        return fc_items, visible_text

    async def _emit_tool_call_items(
        self,
        response_id: str,
        fc_items: list[ConversationItem],
        start_output_index: int = 1,
    ) -> None:
        """Stream each function_call as its OWN output item (output_item.added +
        arguments delta/done + output_item.done), AFTER the assistant message
        item's done so output order is monotonic. Each carries its own item id (so
        clients correlate the deltas) and call_id. Shared by the cascade and
        native-omni paths."""
        for _fc_i, _fc_item in enumerate(fc_items):
            _fc_oidx = start_output_index + _fc_i
            await self.send_event(
                _event(
                    "response.output_item.added",
                    response_id=response_id,
                    output_index=_fc_oidx,
                    item={
                        "id": _fc_item.item_id,
                        "object": "realtime.item",
                        "type": "function_call",
                        "status": "in_progress",
                        "name": _fc_item.name,
                        "call_id": _fc_item.call_id,
                        "arguments": "",
                    },
                )
            )
            await self.send_event(
                _event(
                    RealtimeEvent.RESPONSE_FUNCTION_CALL_ARGUMENTS_DELTA,
                    response_id=response_id,
                    item_id=_fc_item.item_id,
                    output_index=_fc_oidx,
                    call_id=_fc_item.call_id,
                    name=_fc_item.name,
                    delta=_fc_item.arguments,
                )
            )
            await self.send_event(
                _event(
                    RealtimeEvent.RESPONSE_FUNCTION_CALL_ARGUMENTS_DONE,
                    response_id=response_id,
                    item_id=_fc_item.item_id,
                    output_index=_fc_oidx,
                    call_id=_fc_item.call_id,
                    name=_fc_item.name,
                    arguments=_fc_item.arguments,
                )
            )
            await self.send_event(
                _event(
                    "response.output_item.done",
                    response_id=response_id,
                    output_index=_fc_oidx,
                    item=_fc_item.to_dict(),
                )
            )

    async def _generate_response(
        self,
        response_id: str,
        item_id: str,
        modalities: list[str],
        config: dict,
    ) -> None:
        """Generate a response and stream deltas back."""
        # Native-omni path: one unified Qwen3-Omni model produces the reply text
        # AND its speech in a single shared-context pass (Thinker+Talker), instead
        # of the LLM→(separate)TTS cascade below. Opt-in via YUNSHU_REALTIME_OMNI;
        # off by default so the cascade behaviour is untouched. When omni is
        # env-enabled but the model can't actually speak (no Talker / load fails),
        # _omni_realtime_active() is False → fall through to the cascade below.
        if _omni_realtime_active():
            await self._generate_response_omni(response_id, item_id, modalities, config)
            return
        # Create cancel_event so engine can check for cancellation
        self._cancel_event = _ResponseCancel()
        # (self-audit R2): fresh response → no terminal response.done yet.
        self._response_done_emitted = False
        try:
            # honor per-response config overrides (instructions/voice/
            # tools) from response.create — previously only session-level values
            # were used, so a turn-specific instruction/voice/tool set was ignored.
            _instr_override = config.get("instructions")
            messages = self._build_messages(
                instructions_override=_instr_override, input_items=config.get("input")
            )
            if not messages:
                await self.send_event(
                    _event(
                        RealtimeEvent.ERROR,
                        error={
                            "message": "No messages in conversation",
                            "type": "server_error",
                        },
                    )
                )
                # an `error` event does NOT terminate a response in the
                # Realtime protocol — the response stays in_progress until
                # response.done. These two early returns emitted ONLY the error, so
                # the client's response future never resolved → per-turn deadlock
                # (the SDK also refuses to start the next response while one is
                # "active"). Emit the terminal response.done(failed), mirroring the
                # OOM/Exception paths. (_close_response_item is a no-op here — the
                # output item isn't open yet — but kept for symmetry/future-proofing.)
                await self._close_response_item(
                    response_id, item_id, status="incomplete"
                )
                await self.send_event(
                    _event(
                        RealtimeEvent.RESPONSE_DONE,
                        response={
                            "id": response_id,
                            "object": "realtime.response",
                            "status": "failed",
                            "error": "No messages in conversation",
                        },
                    )
                )
                self._response_done_emitted = True
                return

            engine = self._resolve_engine()
            if engine is None:
                await self.send_event(
                    _event(
                        RealtimeEvent.ERROR,
                        error={
                            "message": "No engine available",
                            "type": "server_error",
                        },
                    )
                )
                # see above — emit the terminal response.done so the client
                # doesn't hang when the (per-response) model is unavailable mid-session.
                await self._close_response_item(
                    response_id, item_id, status="incomplete"
                )
                await self.send_event(
                    _event(
                        RealtimeEvent.RESPONSE_DONE,
                        response={
                            "id": response_id,
                            "object": "realtime.response",
                            "status": "failed",
                            "error": "No engine available",
                        },
                    )
                )
                self._response_done_emitted = True
                return

            # the per-response cap is `max_response_output_tokens` (same name
            # as the session field), NOT `max_output_tokens` — reading the wrong key
            # silently ignored every client-supplied per-response cap. AND this path
            # skipped the string-coercion SessionConfig.update applies, so a documented
            # value like "inf" (or any string) flowed verbatim into stream_chat(max_tokens=)
            # → mlx-lm compares the counter against a str → every such turn failed.
            max_tokens = _coerce_max_response_tokens(
                config.get(
                    "max_response_output_tokens",
                    self.session.max_response_output_tokens,
                ),
                self.session.max_response_output_tokens,
            )
            # per-response temperature was likewise unvalidated — a non-numeric
            # override (e.g. "high") reached the sampler and failed the turn. Fall back.
            temperature = config.get("temperature", self.session.temperature)
            try:
                temperature = float(temperature)
            except (TypeError, ValueError):
                temperature = self.session.temperature
            # Sampling the client never set (session.update / response.create) comes from the
            # model's generation_config, then the API default (sampling_defaults.py).
            from ..sampling_defaults import fill_sampling, model_path_for

            _explicit = self.session._explicit_sampling
            _smp: dict = {
                f: (getattr(self.session, f, None) if f in _explicit else None)
                for f in (
                    "top_p",
                    "top_k",
                    "min_p",
                    "repetition_penalty",
                    "frequency_penalty",
                    "presence_penalty",
                )
            }
            _smp["temperature"] = (
                temperature
                if ("temperature" in config or "temperature" in _explicit)
                else None
            )
            fill_sampling(_smp, model_path_for(self.session.model))
            temperature = _smp["temperature"]
            # SNAPSHOT the config this response depends on at creation time. The
            # receive loop runs concurrently with this generation task and a mid-response
            # session.update mutates self.session live — reading tools/model/voice live could
            # parse tool calls against a different tool set or synthesize audio in a voice the
            # response was not created with. Use the snapshot throughout this response.
            # per-response overrides win over the session snapshot.
            # `tools` uses "in config" (an explicit empty list disables tools for
            # this turn); voice falls back to the session voice.
            _snap_tools = config.get("tools", self.session.tools)
            # per-response tool_choice override (falls back to the session default),
            # snapshotted like tools/voice so a mid-response session.update can't change it.
            _snap_tool_choice = config.get(
                "tool_choice", getattr(self.session, "tool_choice", "auto")
            )
            # the cascade text model must be told about the declared tools, else
            # tool parsing below can never fire.
            # Native template tools for an engine whose chat template renders them (the
            # call format its parser expects, and the tool grammar); otherwise the generic
            # tool prompt joins the system message.
            _native_tools = None
            if _snap_tools:
                check = getattr(engine, "supports_native_tools", None)
                try:
                    native = bool(callable(check) and check())
                except Exception:
                    native = False
                if native:
                    _native_tools = {
                        "tools": _chat_tools(_snap_tools),
                        "tool_choice": _chat_tool_choice(_snap_tool_choice),
                    }
                else:
                    messages = _with_tools_system(
                        messages, _snap_tools, _snap_tool_choice
                    )
            # response.create with conversation="none" is an OUT-OF-BAND response —
            # the generated output is delivered to the client but must NOT be appended to the
            # persistent conversation, else the next normal turn's prompt (_build_messages reads
            # self.conversation.items) wrongly includes this side-query (e.g. a guardrail /
            # classification call). The response output events still fire; only the history
            # writes + the conversation.item.created signal are suppressed.
            _oob = config.get("conversation") == "none"
            _snap_model = self.session.model
            _snap_voice = config.get("voice") or self.session.voice
            # per-response output_audio_format override (a documented OpenAI Realtime
            # per-response field), snapshotted like voice. _encode_output_audio used to read
            # self.session.output_audio_format LIVE, so a per-response override (e.g. session
            # pcm16 + response.create output_audio_format=g711_ulaw) was silently dropped and
            # the audio was encoded at the wrong format/rate (the class). An invalid value
            # falls back to the session format (mirrors SessionConfig.update validation).
            _snap_out_fmt = config.get("output_audio_format")
            if _snap_out_fmt not in self.session.SUPPORTED_AUDIO_FORMATS:
                _snap_out_fmt = self.session.output_audio_format

            # emit the required OpenAI-Realtime lifecycle events that announce the
            # output item + content part. SDK clients register the output item from
            # response.output_item.added (carrying output_index + the item shell); without it
            # the subsequent text deltas reference an item/index the client never saw and are
            # dropped. Chain: output_item.added → content_part.added → deltas →
            # content_part.done → output_item.done → response.done.
            # (self-audit R1): mark the output item OPEN *before* emitting the open
            # events, not after. A cancel/barge-in landing during either send's await would
            # otherwise leave the flag False → _close_response_item early-returns → dangling
            # in-progress item (the very leak c7a7ad4 set out to fix, residual window). Setting
            # it first means the close path always balances; the worst case is an early
            # output_item.done for an item whose .added send was interrupted, which SDK clients
            # tolerate far better than a never-closed in-progress item.
            self._response_item_open = True
            await self.send_event(
                _event(
                    "response.output_item.added",
                    response_id=response_id,
                    output_index=0,
                    item={
                        "id": item_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "status": "in_progress",
                    },
                )
            )
            await self.send_event(
                _event(
                    "response.content_part.added",
                    response_id=response_id,
                    item_id=item_id,
                    output_index=0,
                    content_index=0,
                    part=self._content_part(""),
                )
            )

            full_text = ""
            self._partial_text = ""
            self._partial_oob = _oob
            _usage_pt = 0  # prompt tokens
            _usage_ct = 0  # completion tokens

            # Extract session-level generation parameters
            _stop = config.get("stop") or getattr(self.session, "stop", None)
            _stop_token_ids = config.get("stop_token_ids")
            _thinking_budget = config.get("thinking_budget")
            _priority = config.get("priority", 0)

            async for output in engine.generate_stream(
                prompt=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=_smp["top_p"],
                top_k=_smp["top_k"],
                min_p=_smp["min_p"],
                repetition_penalty=_smp["repetition_penalty"],
                frequency_penalty=_smp["frequency_penalty"],
                presence_penalty=_smp["presence_penalty"],
                logit_bias=getattr(self.session, "logit_bias", None),
                enable_thinking=getattr(self.session, "enable_thinking", False),
                thinking_budget=_thinking_budget,
                stop=_stop,
                stop_token_ids=_stop_token_ids,
                seed=getattr(self.session, "seed", None),
                cancel_event=self._engine_cancel(),
                **(_native_tools or {}),
            ):
                if getattr(output, "error", None):
                    raise EngineStreamError(str(output.error))
                if output.token_text:
                    full_text += output.token_text
                    self._partial_text = full_text
                    if "text" in modalities:
                        await self.send_event(
                            _event(
                                RealtimeEvent.RESPONSE_TEXT_DELTA,
                                response_id=response_id,
                                item_id=item_id,
                                output_index=0,
                                content_index=0,
                                delta=output.token_text,
                            )
                        )
                    # stream the transcript for audio responses (see above).
                    if "audio" in modalities:
                        await self.send_event(
                            _event(
                                RealtimeEvent.RESPONSE_AUDIO_TRANSCRIPT_DELTA,
                                response_id=response_id,
                                item_id=item_id,
                                output_index=0,
                                content_index=0,
                                delta=output.token_text,
                            )
                        )
                if getattr(output, "prompt_tokens", 0):
                    _usage_pt = output.prompt_tokens
                if getattr(output, "completion_tokens", 0):
                    _usage_ct = max(_usage_ct, output.completion_tokens)
                if output.finish_reason:
                    break

            # text done
            if "text" in modalities:
                await self.send_event(
                    _event(
                        RealtimeEvent.RESPONSE_TEXT_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                        text=full_text,
                    )
                )
            # finalize the audio transcript stream for audio responses.
            if "audio" in modalities:
                await self.send_event(
                    _event(
                        RealtimeEvent.RESPONSE_AUDIO_TRANSCRIPT_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                        transcript=full_text,
                    )
                )
            # close the content part (required by the protocol; was missing).
            await self.send_event(
                _event(
                    "response.content_part.done",
                    response_id=response_id,
                    item_id=item_id,
                    output_index=0,
                    content_index=0,
                    part=self._content_part(full_text),
                )
            )

            # Check for tool calls in the response (against the snapshotted tool set/model).
            tool_calls = None
            _visible_text = full_text
            # the realtime streaming path never separates reasoning, so an
            # enable_thinking session would replay the whole <think>…</think> chain-of-thought
            # into the next turn's prompt (and TTS it) — the leak class,
            # un-propagated here. Strip it from the stored transcript (no-op without markup).
            if "<think" in full_text:
                from ..streaming import extract_thinking

                try:
                    _, _visible_text = extract_thinking(full_text, _snap_model)
                except Exception:
                    _visible_text = full_text
            # honor tool_choice="none" — the client explicitly wants a plain-text
            # turn, so do NOT parse/emit tool calls even when tools are present. The realtime
            # path previously parsed unconditionally (the sibling of the anthropic / chat
            # tool_choice enforcement, which realtime lacked) → a function_call leaked out when
            # the client asked for none. "auto"/"required"/a named-function dict keep parsing
            # (post-gen "required"/named forcing isn't feasible here — it stays prompt-advised).
            if _snap_tools:
                # The stored transcript never carries tool-call markup (it would
                # leak into the next prompt, duplicate the call and be spoken);
                # when nothing visible remains, _build_messages skips the empty
                # message so the turn is represented once by the function_call
                # item. tool_choice="none" drops the calls themselves.
                _calls, _visible_text = self._parse_tool_calls(
                    _visible_text, _snap_tools
                )
                if _snap_tool_choice != "none" and _calls:
                    tool_calls = _calls
            self._partial_text = _visible_text  # what TTS speaks (a cancel keeps it)

            # persist each tool call as a function_call item so it's in history
            # WITH its call_id. The client returns a function_call_output carrying the same
            # call_id; _build_messages then pairs the assistant tool_call with the tool
            # result for the next turn. the streamed events (output_item.added +
            # arguments delta/done + output_item.done) are emitted AFTER the message item's
            # output_item.done below, each as its OWN output item at a distinct output_index
            # with its OWN item id — the old code streamed them under the assistant MESSAGE
            # item_id at output_index 0 (colliding with the text item) and never sent
            # output_item.added, so SDK clients keying on output_item.added missed the call.
            _fc_items = []
            if tool_calls:
                for tc in tool_calls:
                    _fc_item = ConversationItem(
                        item_id=f"item_{uuid.uuid4().hex[:24]}",
                        item_type="function_call",
                        call_id=f"call_{uuid.uuid4().hex[:8]}",
                        name=tc.name,
                        arguments=tc.arguments,
                    )
                    _fc_item.status = "completed"
                    # out-of-band (conversation="none") tool calls are still streamed
                    # to the client (via the output_item events below) but NOT persisted.
                    if not _oob:
                        self.conversation.add_item(_fc_item)
                    _fc_items.append(_fc_item)

            # Audio output: synthesize text to speech if audio modality is requested
            # .
            if "audio" in modalities and _visible_text:
                await self._synthesize_audio_response(
                    _visible_text,
                    response_id,
                    item_id,
                    voice=_snap_voice,
                    out_fmt=_snap_out_fmt,
                )
            elif "audio" in modalities:
                # audio was requested but this turn produced no visible text
                # (empty / tool-only) → no synthesis runs, but the client still expects a
                # terminal audio event for the turn. Emit a bare response.audio.done.
                await self.send_event(
                    _event(
                        RealtimeEvent.RESPONSE_AUDIO_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                    )
                )

            # Add assistant item to conversation. when audio was
            # synthesized, store the reply as an AUDIO content part carrying the
            # transcript + a duration_ms estimate. The old text-only part made
            # conversation.item.truncate a silent NO-OP (it only trims audio parts)
            # → after a barge-in the model re-saw the FULL reply. _build_messages
            # already reads the transcript from audio parts, and truncate trims it
            # proportionally to audio_end_ms — so this single change makes barge-in
            # truncation actually work. (duration_ms is a speech-rate estimate; only
            # a non-zero duration is needed for the proportional trim.)
            if "audio" in modalities and _visible_text:
                content_parts = [
                    {
                        "type": "audio",
                        "transcript": _visible_text,
                        "duration_ms": max(1, len(_visible_text) * 70),
                    }
                ]
            else:
                content_parts = [{"type": "text", "text": _visible_text}]
            if tool_calls:
                for tc in tool_calls:
                    content_parts.append(
                        {
                            "type": "function_call",
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    )
            assistant_item = ConversationItem(
                item_id=item_id,
                item_type="message",
                role="assistant",
                content=content_parts,
            )
            assistant_item.status = "completed"
            # skip persisting + signalling conversation.item.created for an
            # out-of-band response (conversation="none"); the output_item.done + response.done
            # events below still deliver the assistant turn to the client.
            if not _oob:
                self.conversation.add_item(assistant_item)
                await self.send_event(
                    _event(
                        "conversation.item.created",
                        item=assistant_item.to_dict(),
                    )
                )

            # close the output item before response.done (required by protocol).
            await self.send_event(
                _event(
                    "response.output_item.done",
                    response_id=response_id,
                    output_index=0,
                    item=assistant_item.to_dict(),
                )
            )
            self._response_item_open = False  # closed on the happy path

            # now stream each function_call as its own output item at output_index
            # 1+i, AFTER the message item's done so output order is monotonic. Each carries
            # its OWN item id (so clients correlate the deltas) and call_id.
            for _fc_i, _fc_item in enumerate(_fc_items):
                _fc_oidx = 1 + _fc_i
                await self.send_event(
                    _event(
                        "response.output_item.added",
                        response_id=response_id,
                        output_index=_fc_oidx,
                        item={
                            "id": _fc_item.item_id,
                            "object": "realtime.item",
                            "type": "function_call",
                            "status": "in_progress",
                            "name": _fc_item.name,
                            "call_id": _fc_item.call_id,
                            "arguments": "",
                        },
                    )
                )
                await self.send_event(
                    _event(
                        RealtimeEvent.RESPONSE_FUNCTION_CALL_ARGUMENTS_DELTA,
                        response_id=response_id,
                        item_id=_fc_item.item_id,
                        output_index=_fc_oidx,
                        call_id=_fc_item.call_id,
                        name=_fc_item.name,
                        delta=_fc_item.arguments,
                    )
                )
                await self.send_event(
                    _event(
                        RealtimeEvent.RESPONSE_FUNCTION_CALL_ARGUMENTS_DONE,
                        response_id=response_id,
                        item_id=_fc_item.item_id,
                        output_index=_fc_oidx,
                        call_id=_fc_item.call_id,
                        name=_fc_item.name,
                        arguments=_fc_item.arguments,
                    )
                )
                await self.send_event(
                    _event(
                        "response.output_item.done",
                        response_id=response_id,
                        output_index=_fc_oidx,
                        item=_fc_item.to_dict(),
                    )
                )

            self._last_usage = (_usage_pt, _usage_ct)  # counted to the session key
            # response.done — include usage so metering clients get token counts.
            await self.send_event(
                _event(
                    RealtimeEvent.RESPONSE_DONE,
                    response={
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "cancelled"
                        if (
                            self._cancel_event is not None
                            and self._cancel_event.is_set()
                        )
                        else "completed",
                        "output": [assistant_item.to_dict()]
                        + [fi.to_dict() for fi in _fc_items],
                        "usage": {
                            "total_tokens": _usage_pt + _usage_ct,
                            "input_tokens": _usage_pt,
                            "output_tokens": _usage_ct,
                        },
                    },
                )
            )
            self._response_done_emitted = True  # (self-audit R2)

            # Record metrics
            try:
                from ..middleware.metrics import get_metrics

                get_metrics().record_inference()
            except Exception:
                logger.debug("metrics recording failed", exc_info=True)

        except asyncio.CancelledError:
            # Do NOT send response.done here. The caller (_handle_response_cancel)
            # is responsible for the full teardown sequence: audio.done THEN
            # response.done. Sending response.done here causes wrong protocol
            # ordering (response.done before audio.done) and duplicates the
            # response.done event.
            pass
        except MemoryError:
            logger.error("Realtime generation OOM", exc_info=True)
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={"message": "Out of GPU memory", "type": "memory_error"},
                )
            )
            await self._close_response_item(response_id, item_id, status="incomplete")
            await self.send_event(
                _event(
                    RealtimeEvent.RESPONSE_DONE,
                    response={
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "failed",
                        "error": "Out of GPU memory",
                    },
                )
            )
            self._response_done_emitted = True  # (self-audit R2)
        except Exception as e:
            logger.error(f"Realtime generation error: {e}", exc_info=True)
            _err_message = (
                str(e) if isinstance(e, EngineStreamError) else "Internal server error"
            )
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={"message": _err_message, "type": "server_error"},
                )
            )
            await self._close_response_item(response_id, item_id, status="incomplete")
            await self.send_event(
                _event(
                    RealtimeEvent.RESPONSE_DONE,
                    response={
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "failed",
                        "status_details": {
                            "type": "failed",
                            "error": {
                                "type": "server_error",
                                "code": "generation_failed",
                            },
                        },
                        "error": "Generation failed",
                    },
                )
            )
            self._response_done_emitted = True  # (self-audit R2)
        finally:
            # Only clear if this task is still the active response.
            # Prevents race: cancel → new response.create → old finally wipes new task ref.
            if self._active_response is asyncio.current_task():
                self._active_response = None
                self._active_modalities = []
                self._cancel_event = None

    def _latest_user_image_ref(self) -> str | None:
        """Return an image reference (url / data-URI / path) from the most recent
        user turn, if any — so native-omni vision-in works over the realtime socket.
        Scans the raw conversation items (content parts keep the image, unlike the
        flattened text prompt)."""
        for item in reversed(self.conversation.items):
            if getattr(item, "role", None) != "user":
                continue
            content = getattr(item, "content", None)
            if not isinstance(content, list):
                return None
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in ("input_image", "image_url", "image"):
                    iu = part.get("image_url") or part.get("image")
                    if isinstance(iu, dict):
                        iu = iu.get("url")
                    if isinstance(iu, str) and iu:
                        return iu
            return None  # most recent user turn had no image
        return None

    async def _generate_response_omni(
        self,
        response_id: str,
        item_id: str,
        modalities: list[str],
        config: dict,
    ) -> None:
        """Native-omni realtime response: ONE unified model (Qwen3-Omni
        Thinker+Talker) produces the reply text AND its speech in a single
        shared-context pass, replacing the LLM→(separate)TTS cascade. The audio
        carries the model's own Talker voice, not a downstream TTS voice.

        Emits the same OpenAI-Realtime event chain as the cascade path
        (output_item.added → content_part.added → text/transcript+audio deltas →
        transcript.done → audio.done → content_part.done → output_item.done →
        response.done) so SDK clients see no protocol difference. Mirrors the
        cascade's cancel contract: swallow CancelledError with `pass` and never
        double-emit response.done (the cancel handler owns terminal teardown)."""
        import base64

        self._cancel_event = _ResponseCancel()
        self._response_done_emitted = False
        # Native speech-in: prefer the user's RAW committed audio over the ASR
        # transcript (consume it so it can't bleed into the next turn). When present,
        # the audio IS the query and the text turn carries only the persona.
        _audio_in = self._last_user_audio
        self._last_user_audio = None
        _tmp_audio_path: str | None = None
        _img_tmp: list[str] = []
        try:
            _instr_override = config.get("instructions")
            _messages = self._build_messages(
                instructions_override=_instr_override, input_items=config.get("input")
            )
            _audio_path: str | None = None
            # Native vision-in: an image on the latest user turn is fed to the omni
            # model too (OmniEngine.stream supports image_path) — the realtime socket
            # previously dropped it. Resolve a data-URI / URL / path → temp file.
            _image_path: str | None = None
            _img_ref = self._latest_user_image_ref()
            if _img_ref:
                from .omni import _resolve_media

                with contextlib.suppress(Exception):
                    _image_path = await _resolve_media(_img_ref, "image", _img_tmp)
            if _audio_in and _audio_in[0]:
                pcm_bytes, in_rate = _audio_in
                _tmp_audio_path = _write_pcm16_wav(pcm_bytes, in_rate)
                _audio_path = _tmp_audio_path
                # persona-only text; the spoken audio is the user's actual turn
                prompt = _omni_system_text(_messages) or "Respond to the user's speech."
            else:
                prompt = _messages_to_omni_prompt(_messages)
            if not prompt:
                await self.send_event(
                    _event(
                        RealtimeEvent.ERROR,
                        error={
                            "message": "No messages in conversation",
                            "type": "server_error",
                        },
                    )
                )
                await self._close_response_item(
                    response_id, item_id, status="incomplete"
                )
                await self.send_event(
                    _event(
                        RealtimeEvent.RESPONSE_DONE,
                        response={
                            "id": response_id,
                            "object": "realtime.response",
                            "status": "failed",
                            "error": "No messages in conversation",
                        },
                    )
                )
                self._response_done_emitted = True
                return

            _snap_voice = config.get("voice") or self.session.voice
            _snap_out_fmt = config.get("output_audio_format")
            if _snap_out_fmt not in self.session.SUPPORTED_AUDIO_FORMATS:
                _snap_out_fmt = self.session.output_audio_format
            _oob = config.get("conversation") == "none"
            # SNAPSHOT the tool set / choice for this response (mirrors the cascade's
            # _snap_tools rationale — a concurrent session.update must not change the
            # tools a response was created with). An explicit empty list in config
            # disables tools for the turn. Tool injection + parsing run ONLY when
            # tools are present, so the common no-tools voice path is unchanged.
            _snap_tools = config.get("tools", self.session.tools)
            _snap_tool_choice = config.get(
                "tool_choice", getattr(self.session, "tool_choice", "auto")
            )
            # Inject tool definitions into the omni prompt as a system instruction so
            # the Thinker emits <tool_call>… markup (OmniEngine.stream takes one prompt
            # string, not a chat-message list, so we PREPEND rather than add a system
            # message). Persona/history already live in `prompt`; prepending keeps them
            # intact. tool_choice is honored inside _omni_tools_prompt.
            if _snap_tools:
                _tools_sys = _omni_tools_prompt(_snap_tools, _snap_tool_choice)
                if _tools_sys:
                    prompt = f"{_tools_sys}\n\n{prompt}" if prompt else _tools_sys

            from .omni import _get_omni_engine

            eng = _get_omni_engine()

            # Lifecycle open (flag set BEFORE the awaits so a cancel landing mid-send
            # still balances via _close_response_item — mirrors the cascade's R1 fix).
            self._response_item_open = True
            await self.send_event(
                _event(
                    "response.output_item.added",
                    response_id=response_id,
                    output_index=0,
                    item={
                        "id": item_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "status": "in_progress",
                    },
                )
            )
            await self.send_event(
                _event(
                    "response.content_part.added",
                    response_id=response_id,
                    item_id=item_id,
                    output_index=0,
                    content_index=0,
                    part=self._content_part(""),
                )
            )

            full_text = ""
            self._partial_text = ""
            self._partial_oob = _oob
            self._pcm16_lin_state = None
            self._g711_lin_state = None
            self._g711_resample_remainder = b""
            # Once the Thinker starts emitting tool-call markup, stop streaming the
            # text-transcript AND Talker audio for it — the call is delivered as a
            # function_call item, not spoken aloud or shown as transcript. Without this the
            # Talker would VOCALIZE the <tool_call>{…} JSON. Only fires for tool sessions
            # (gated on _snap_tools); the cleaned transcript still ships in transcript.done.
            _suppress_stream = False
            async for ch in eng.stream(
                prompt,
                audio_path=_audio_path,
                image_path=_image_path,
                speaker=_snap_voice or None,
            ):
                if ch.kind == "text":
                    if not ch.data:
                        continue
                    full_text += ch.data
                    self._partial_text = full_text
                    # Trip suppression as soon as the turn looks like a tool call —
                    # either <tool_call> markup OR (Qwen3-Omni) a bare-JSON payload that
                    # starts the turn with `{`/`[`. Catching the leading brace keeps the
                    # Talker from vocalizing the JSON (only the first token can leak).
                    if _snap_tools and not _suppress_stream:
                        _ft = full_text.lstrip()
                        if "<tool_call" in full_text or _ft[:1] in ("{", "["):
                            _suppress_stream = True
                    if "text" in modalities and not _suppress_stream:
                        await self.send_event(
                            _event(
                                RealtimeEvent.RESPONSE_TEXT_DELTA,
                                response_id=response_id,
                                item_id=item_id,
                                output_index=0,
                                content_index=0,
                                delta=ch.data,
                            )
                        )
                    if "audio" in modalities and not _suppress_stream:
                        await self.send_event(
                            _event(
                                RealtimeEvent.RESPONSE_AUDIO_TRANSCRIPT_DELTA,
                                response_id=response_id,
                                item_id=item_id,
                                output_index=0,
                                content_index=0,
                                delta=ch.data,
                            )
                        )
                elif (
                    ch.kind == "audio"
                    and "audio" in modalities
                    and not _suppress_stream
                ):
                    pcm = _f32_to_pcm16_bytes(ch.data)  # Talker f32 @ eng.sample_rate
                    _omni_sr = getattr(eng, "sample_rate", 24000)
                    out, _csz = self._encode_output_audio(
                        pcm, _omni_sr, fmt=_snap_out_fmt
                    )
                    offset = 0
                    while offset < len(out):
                        sub = out[offset : offset + _csz]
                        await self.send_event(
                            _event(
                                RealtimeEvent.RESPONSE_AUDIO_DELTA,
                                response_id=response_id,
                                item_id=item_id,
                                output_index=0,
                                content_index=0,
                                delta=base64.b64encode(sub).decode(),
                            )
                        )
                        offset += _csz

            # Parse tool calls from the Thinker text and strip their markup (+ any
            # reasoning) from the visible transcript so it isn't spoken or leaked
            # into the next turn's prompt. Gated on tools → without them
            # _visible_text IS full_text and the no-tools voice path is byte-for-byte
            # unchanged. Use the omni model id for the parser dialect hint.
            _fc_items: list[ConversationItem] = []
            _visible_text = full_text
            if _snap_tools:
                _snap_model = getattr(eng, "model_path", None) or self.session.model
                _fc_items, _visible_text = self._extract_visible_and_tool_calls(
                    full_text, _snap_tools, _snap_tool_choice, _snap_model, _oob
                )
            self._partial_text = _visible_text

            if "text" in modalities:
                # the cascade path always closed the text stream; the omni
                # path forgot, so a text-modality client never saw text.done.
                await self.send_event(
                    _event(
                        RealtimeEvent.RESPONSE_TEXT_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                        text=_visible_text,
                    )
                )
            if "audio" in modalities:
                await self.send_event(
                    _event(
                        RealtimeEvent.RESPONSE_AUDIO_TRANSCRIPT_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                        transcript=_visible_text,
                    )
                )
                await self.send_event(
                    _event(
                        RealtimeEvent.RESPONSE_AUDIO_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                    )
                )
            await self.send_event(
                _event(
                    "response.content_part.done",
                    response_id=response_id,
                    item_id=item_id,
                    output_index=0,
                    content_index=0,
                    part=self._content_part(_visible_text),
                )
            )

            # Store the reply as an audio part (transcript + duration estimate) when
            # audio was produced, so conversation.item.truncate can trim it on barge-in
            # — same rationale as the cascade path.
            if "audio" in modalities and _visible_text:
                content_parts: list[dict] = [
                    {
                        "type": "audio",
                        "transcript": _visible_text,
                        "duration_ms": max(1, len(_visible_text) * 70),
                    }
                ]
            else:
                content_parts = [{"type": "text", "text": _visible_text}]
            if _fc_items:
                for _fc in _fc_items:
                    content_parts.append(
                        {
                            "type": "function_call",
                            "name": _fc.name,
                            "arguments": _fc.arguments,
                        }
                    )
            assistant_item = ConversationItem(
                item_id=item_id,
                item_type="message",
                role="assistant",
                content=content_parts,
            )
            assistant_item.status = "completed"
            if not _oob:
                self.conversation.add_item(assistant_item)
                await self.send_event(
                    _event(
                        "conversation.item.created",
                        item=assistant_item.to_dict(),
                    )
                )
            await self.send_event(
                _event(
                    "response.output_item.done",
                    response_id=response_id,
                    output_index=0,
                    item=assistant_item.to_dict(),
                )
            )
            self._response_item_open = False
            # Stream each function_call as its own output item AFTER the message
            # item's done (shared with the cascade path).
            await self._emit_tool_call_items(
                response_id, _fc_items, start_output_index=1
            )
            await self.send_event(
                _event(
                    RealtimeEvent.RESPONSE_DONE,
                    response={
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "cancelled"
                        if (
                            self._cancel_event is not None
                            and self._cancel_event.is_set()
                        )
                        else "completed",
                        "output": [assistant_item.to_dict()]
                        + [fi.to_dict() for fi in _fc_items],
                        "usage": {
                            "total_tokens": 0,
                            "input_tokens": 0,
                            "output_tokens": 0,
                        },
                    },
                )
            )
            self._response_done_emitted = True
        except asyncio.CancelledError:
            # Cancel handler owns the terminal teardown (audio.done → response.done).
            pass
        except Exception as e:
            logger.error(f"Realtime omni generation error: {e}", exc_info=True)
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={"message": "Internal server error", "type": "server_error"},
                )
            )
            await self._close_response_item(response_id, item_id, status="incomplete")
            await self.send_event(
                _event(
                    RealtimeEvent.RESPONSE_DONE,
                    response={
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "failed",
                        "error": "Generation failed",
                    },
                )
            )
            self._response_done_emitted = True
        finally:
            if _tmp_audio_path:
                import os

                with contextlib.suppress(OSError):
                    os.unlink(_tmp_audio_path)
            for _p in _img_tmp:
                import os

                with contextlib.suppress(OSError):
                    os.unlink(_p)
            if self._active_response is asyncio.current_task():
                self._active_response = None
                self._active_modalities = []
                self._cancel_event = None

    async def _handle_response_cancel(self, event: dict) -> None:
        """Handle response.cancel — abort current generation with audio truncation.

        Cancels the active response task. If audio was being streamed,
        sends response.audio.done to signal the client to truncate playback.
        Per OpenAI Realtime API protocol, audio.done must be sent BEFORE
        response.done.

        Terminal events (audio.done + response.done) are sent under the send
        lock to prevent interleaving with events from a subsequent response.create
        that arrives immediately after cancel.
        """
        task = self._active_response
        if not (task and not task.done()):
            # response.cancel with no active response was a SILENT no-op; OpenAI
            # returns an error so a client awaiting an acknowledgment doesn't hang.
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "type": "invalid_request_error",
                        "code": "response_cancel_not_active",
                        "message": "Cancellation failed: no active response found.",
                    },
                )
            )
            return
        if task and not task.done():
            # Capture task attributes before cancelling (cancel triggers finally which
            # sets self._active_response = None).
            response_id = getattr(task, "_response_id", "")
            item_id = getattr(task, "_item_id", "")
            # Capture audio modality BEFORE awaiting the task, because the task's
            # finally block clears self._active_modalities to [].
            _had_audio = "audio" in self._active_modalities
            self._obuf_cleared = True  # output_audio_buffer.cleared instead of .stopped
            # Signal the cancel_event so the engine can stop mid-generation
            if self._cancel_event is not None:
                self._cancel_event.set()
            task.cancel()
            # Await the cancelled task to ensure its finally block runs before we
            # return, preventing a race with a subsequent response.create.
            with contextlib.suppress(asyncio.CancelledError):
                await task
            # (self-audit R2): if the generation task already finished its
            # happy/OOM/error path before task.cancel() took effect (it honored
            # _cancel_event and completed in the same scheduling window), it ALREADY
            # emitted a terminal response.done. Emitting our cancel terminals now would
            # send a SECOND response.done (one completed/failed + one cancelled). The
            # task swallows CancelledError with `pass` (no response.done), so
            # _response_done_emitted is the reliable discriminator (task.cancelled()
            # would be False either way). If a terminal was already sent, stop here.
            if self._response_done_emitted:
                return
            # Per OpenAI Realtime API protocol ordering:
            # 1. audio.done FIRST (if audio modality was active)
            # 2. response.done SECOND
            # Use locked send to prevent interleaving with a new response.create
            if _had_audio and self._audio_done_for != response_id:
                await self._locked_send_event(
                    _event(
                        RealtimeEvent.RESPONSE_AUDIO_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                    )
                )
            # Keep what was generated as an incomplete assistant item: without it
            # conversation.item.truncate (sent after a barge-in) finds no item and the
            # model forgets the reply it was interrupted in.
            _kept = await self._keep_interrupted_item(item_id, _had_audio)
            # (self-audit): close the OPEN output item (added but not yet done) so a
            # cancel/barge-in doesn't leave a dangling in-progress item for SDK clients.
            await self._close_response_item(
                response_id, item_id, status="incomplete", text=_kept, locked=True
            )
            await self._locked_send_event(
                _event(
                    RealtimeEvent.RESPONSE_DONE,
                    response={
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "cancelled",
                    },
                )
            )
            self._response_done_emitted = True  # (self-audit R2)

    async def _keep_interrupted_item(self, item_id: str, had_audio: bool) -> str:
        """Add the interrupted response's partial assistant item (status incomplete) to the
        conversation, as OpenAI keeps it, and return its text ("" when nothing was kept)."""
        if self._partial_oob:
            return ""
        text = self._partial_text or ""
        if "<think" in text:
            from ..streaming import extract_thinking

            with contextlib.suppress(Exception):
                _, text = extract_thinking(text, self.session.model)
        if not text or any(it.item_id == item_id for it in self.conversation.items):
            return text
        if had_audio:
            part = {
                "type": "audio",
                "transcript": text,
                "duration_ms": max(1, len(text) * 70),
            }
        else:
            part = {"type": "text", "text": text}
        item = ConversationItem(
            item_id=item_id, item_type="message", role="assistant", content=[part]
        )
        item.status = "incomplete"
        self.conversation.add_item(item)
        await self._locked_send_event(
            _event("conversation.item.created", item=item.to_dict())
        )
        return text

    async def _close_response_item(
        self,
        response_id: str,
        item_id: str,
        status: str = "incomplete",
        text: str = "",
        locked: bool = False,
    ) -> None:
        """Emit content_part.done + output_item.done for an OPEN output item exactly once.

        The lifecycle open events (output_item.added/content_part.added)
        were only closed on the happy path; cancel/barge-in/error left a dangling in-progress
        item. Idempotent via the _response_item_open flag. ``locked`` routes through
        _locked_send_event so it can't interleave with a subsequent response.create.
        """
        if not getattr(self, "_response_item_open", False):
            return
        self._response_item_open = False
        _send = self._locked_send_event if locked else self.send_event
        await _send(
            _event(
                "response.content_part.done",
                response_id=response_id,
                item_id=item_id,
                output_index=0,
                content_index=0,
                part=self._content_part(text),
            )
        )
        await _send(
            _event(
                "response.output_item.done",
                response_id=response_id,
                output_index=0,
                item={
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [self._content_part(text)],
                    "status": status,
                },
            )
        )

    def _engine_cancel(self) -> asyncio.Event | None:
        """The cancel event one engine call of the active response gets (see ``_ResponseCancel``)."""
        ev = self._cancel_event
        return ev.child() if isinstance(ev, _ResponseCancel) else ev

    async def _synthesize_audio_response(
        self,
        text: str,
        response_id: str,
        item_id: str,
        voice: str | None = None,
        out_fmt: str | None = None,
    ) -> None:
        """Synthesize text to audio and stream audio deltas as they're produced.

        Uses synthesize_stream() for token-level audio output when available,
        falling back to synthesize() with 20ms chunking. ``voice`` is the
        snapshot from response-create time so a mid-response session.update can't switch the
        voice halfway through; falls back to the live session voice for other callers.
        ``out_fmt`` is the per-response output_audio_format snapshot, threaded into
        the encoder so a per-response override wins over the session default; falls back to the
        live session format for other callers.
        """
        if voice is None:
            voice = self.session.voice
        if out_fmt is None:
            out_fmt = self.session.output_audio_format
        # fresh response → reset the g711 resampler carry so a leftover
        # from a previous (e.g. barged-in) response can't bleed into this one.
        self._g711_resample_remainder = b""
        # guarantee EXACTLY ONE terminal response.audio.done. The old code only
        # emitted it inside the synthesis loop (before break) and in the except handler — so
        # when manager is None or no entry has synthesize, the loop fell through with NO
        # audio.done and an OpenAI-SDK client tracking per-turn audio state waited forever
        # for the terminal event.
        _audio_done_sent = False

        async def _send_audio_done():
            nonlocal _audio_done_sent
            if _audio_done_sent:
                return
            _audio_done_sent = True
            self._audio_done_for = response_id  # the cancel handler must not repeat it
            try:
                await self.send_event(
                    _event(
                        RealtimeEvent.RESPONSE_AUDIO_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                    )
                )
            except Exception:
                logger.debug("Failed to send audio.done", exc_info=True)

        try:
            from ..engine import get_model_manager

            manager = get_model_manager()
            if manager is None:
                return

            import base64

            for entry in manager.list_entries():
                if entry.is_loaded and hasattr(entry.engine, "synthesize"):
                    engine = entry.engine

                    # Prefer streaming synthesis for token-level audio
                    if hasattr(engine, "synthesize_stream"):
                        _hdr_stripped = False
                        # the engine emits PCM at its REAL sample rate; capture it
                        # so _encode_output_audio resamples to the format target instead of
                        # assuming 24 kHz (a non-24 kHz TTS model otherwise plays at the wrong
                        # pitch/speed). Reset the per-response resampler state.
                        _raw_rate = getattr(engine, "sample_rate", 24000)
                        _in_rate = (
                            int(_raw_rate)
                            if isinstance(_raw_rate, (int, float)) and _raw_rate > 0
                            else 24000
                        )
                        self._pcm16_lin_state = None
                        self._g711_lin_state = None
                        # The response's cancel event (set by a barge-in or response.cancel
                        # before the task is cancelled) reaches the engine so its thread
                        # stops at the next chunk.
                        _tts_kw: dict = {"voice": voice}
                        if (
                            self._cancel_event is not None
                            and "cancel_event"
                            in inspect.signature(engine.synthesize_stream).parameters
                        ):
                            _tts_kw["cancel_event"] = self._cancel_event
                        async for chunk in engine.synthesize_stream(text, **_tts_kw):
                            if chunk.get("is_final"):
                                continue
                            audio = chunk.get("audio", b"")
                            if not audio:
                                continue
                            # Strip the WAV header the first chunk carries → raw PCM16.
                            if not _hdr_stripped:
                                audio = _strip_wav_header(audio)
                                _hdr_stripped = True
                            # Convert to the negotiated output format (g711 → 8 kHz μ/A-law).
                            audio, _csz = self._encode_output_audio(
                                audio, _in_rate, fmt=out_fmt
                            )
                            # Stream in 20ms sub-chunks if the audio chunk is large
                            offset = 0
                            while offset < len(audio):
                                sub = audio[offset : offset + _csz]
                                chunk_b64 = base64.b64encode(sub).decode()
                                await self.send_event(
                                    _event(
                                        RealtimeEvent.RESPONSE_AUDIO_DELTA,
                                        response_id=response_id,
                                        item_id=item_id,
                                        output_index=0,
                                        content_index=0,
                                        delta=chunk_b64,
                                    )
                                )
                                offset += _csz
                    else:
                        _raw_rate = getattr(engine, "sample_rate", 24000)
                        _in_rate = (
                            int(_raw_rate)
                            if isinstance(_raw_rate, (int, float)) and _raw_rate > 0
                            else 24000
                        )
                        self._pcm16_lin_state = None
                        self._g711_lin_state = None
                        result = await engine.synthesize(
                            text,
                            voice=voice,
                        )
                        # AudioEngine.synthesize returns raw WAV bytes; other
                        # engine variants may return an object/dict carrying it.
                        if isinstance(result, bytes | bytearray):
                            audio_data = result
                        else:
                            audio_data = getattr(result, "audio", None)
                            if audio_data is None and isinstance(result, dict):
                                audio_data = result.get("audio")
                        if audio_data is not None:
                            raw_audio = (
                                audio_data
                                if isinstance(audio_data, bytes)
                                else bytes(audio_data)
                            )
                            raw_audio = _strip_wav_header(
                                raw_audio
                            )  # full WAV → raw PCM16
                            raw_audio, _csz = self._encode_output_audio(
                                raw_audio, _in_rate, fmt=out_fmt
                            )  # → output fmt
                            offset = 0
                            while offset < len(raw_audio):
                                chunk = raw_audio[offset : offset + _csz]
                                chunk_b64 = base64.b64encode(chunk).decode()
                                await self.send_event(
                                    _event(
                                        RealtimeEvent.RESPONSE_AUDIO_DELTA,
                                        response_id=response_id,
                                        item_id=item_id,
                                        output_index=0,
                                        content_index=0,
                                        delta=chunk_b64,
                                    )
                                )
                                offset += _csz

                    await _send_audio_done()
                    break
        except Exception as e:
            logger.error(f"TTS error in realtime session: {e}", exc_info=True)
            # Always send audio.done on error so the client is not stuck waiting
            # for a terminal audio event that will never arrive.
            await _send_audio_done()
        finally:
            # covers the no-engine / manager-None fall-through paths that
            # previously emitted no terminal event.
            await _send_audio_done()

    async def _handle_input_audio_buffer_append(self, event: dict) -> None:
        """Handle input_audio_buffer.append — receive audio chunk.

        Accumulates base64-encoded audio data in the session's audio buffer.
        If the negotiated format is g711_ulaw or g711_alaw, decodes to PCM16 first.
        If server-side VAD is enabled, runs energy-based VAD on each chunk
        to detect speech start/stop events.
        """
        audio_b64 = event.get("audio", "")
        if not audio_b64:
            return
        import base64

        chunk = base64.b64decode(audio_b64)

        # Decode g711 to PCM16 if needed (VAD and ASR expect PCM)
        fmt = self.session.input_audio_format
        if fmt == "g711_ulaw":
            chunk = self._decode_g711_ulaw(chunk)
        elif fmt == "g711_alaw":
            chunk = self._decode_g711_alaw(chunk)
        chunk = self._denoise(chunk)

        self._audio_buffer.extend(chunk)

        # cap the buffer. Over the limit → emit a protocol-visible error and
        # discard the buffer + reset VAD state (mirrors input_audio_buffer.clear), rather
        # than letting an un-committing / continuously-speaking client grow RSS unbounded.
        if len(self._audio_buffer) > _max_input_audio_bytes():
            await self.send_event(
                _event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": (
                            "input_audio_buffer exceeded the maximum size; the buffer was "
                            "cleared. Commit more frequently"
                            + (
                                "."
                                if (self.session.turn_detection or {}).get("type")
                                == "server_vad"
                                else " or enable server VAD."
                            )
                        ),
                        "type": "invalid_request_error",
                        "code": "input_audio_buffer_overflow",
                    },
                )
            )
            self._drop_audio()
            self._vad_speaking = False
            self._vad_silence_bytes = 0
            self._pending_user_item_id = None
            self._vad_speech_start_offset = 0
            self._vad_speech_bytes = 0
            self._barge_in_fired = False
            self._reset_silero()
            return

        # Server-side VAD: energy-based detection
        turn_detection = self.session.turn_detection
        if turn_detection and turn_detection.get("type") == "server_vad":
            await self._run_vad(chunk)
            # An always-open mic: while nobody is speaking, idle silence has no
            # use beyond the prefix_padding_ms pre-roll the next utterance keeps, so
            # drop the rest instead of letting it fill the cap (overflow error ~3.5 min).
            if not self._vad_speaking:
                self._trim_idle_audio(turn_detection)

    def _drop_audio(self, count: int | None = None) -> None:
        """Remove the first ``count`` bytes (all when None) of the input buffer, keeping the timeline origin."""
        n = (
            len(self._audio_buffer)
            if count is None
            else min(count, len(self._audio_buffer))
        )
        del self._audio_buffer[:n]
        self._audio_origin += n

    def _trim_idle_audio(self, turn_detection: dict) -> None:
        """Keep only ~prefix_padding_ms of trailing idle audio in the buffer.

        While a response is active, a finished utterance that did not commit (shorter than
        ``barge_in_min_ms``, so no barge-in; speech_stopped skips the commit) stays buffered:
        trimming would cut it away and leave its announced item id dangling. It is merged into
        the next turn. Once the response is over and the audio is trimmed anyway, the stale id
        is dropped so the next utterance gets a fresh one."""
        _resp = self._active_response
        _active = _resp is not None and not _resp.done()
        if _active and self._pending_user_item_id is not None:
            return
        _in_fmt = str(
            getattr(self.session, "input_audio_format", "pcm16") or "pcm16"
        ).lower()
        _sr = 8000 if "g711" in _in_fmt else 24000
        _pad_ms = int(turn_detection.get("prefix_padding_ms", 300))
        keep = max(int(_pad_ms / 1000 * _sr) * 2, 2)
        # Trim in batches (at 2x the pre-roll) so the front delete isn't per chunk.
        if len(self._audio_buffer) > 2 * keep:
            self._drop_audio(len(self._audio_buffer) - keep)
            self._vad_speech_start_offset = 0
            self._pending_user_item_id = None

    def _reset_silero(self) -> None:
        """Drop Silero streaming state so the next utterance starts fresh."""
        self._silero_state = None
        self._silero_leftover = None
        self._silero_lin_state = None

    def _silero_speech_prob(self, audio_chunk: bytes) -> float | None:
        """Speech probability [0,1] for this PCM16 chunk via Silero, or None when
        the backend is disabled/unavailable or there isn't yet a full 32 ms window
        to score. Maintains streaming state (resampler + LSTM + leftover) so windows
        are continuous across the arbitrarily-sized append chunks."""
        model = _get_silero_vad()
        if model is None:
            return None
        try:
            import numpy as np

            _in_fmt = str(
                getattr(self.session, "input_audio_format", "pcm16") or "pcm16"
            ).lower()
            in_rate = 8000 if "g711" in _in_fmt else 24000
            pcm16_16k = self._resample_pcm16_linear(
                audio_chunk, in_rate, SILERO_VAD_RATE, "_silero_lin_state"
            )
            if not pcm16_16k:
                return None
            samples = np.frombuffer(pcm16_16k, "<i2").astype(np.float32) / 32767.0
            if self._silero_leftover is not None and len(self._silero_leftover):
                samples = np.concatenate([self._silero_leftover, samples])
            cs = model._branch(SILERO_VAD_RATE).config.chunk_size
            max_prob: float | None = None
            i = 0
            while i + cs <= len(samples):
                p, self._silero_state = model.feed(
                    samples[i : i + cs], self._silero_state, SILERO_VAD_RATE
                )
                prob = float(np.array(p).reshape(-1)[0])
                max_prob = prob if max_prob is None else max(max_prob, prob)
                i += cs
            self._silero_leftover = samples[i:]  # carry the unscored remainder
            return max_prob
        except Exception:
            logger.debug(
                "Silero VAD scoring failed; falling back to energy", exc_info=True
            )
            return None

    async def _run_vad(self, audio_chunk: bytes) -> None:
        """Voice Activity Detection on an audio chunk: Silero (neural) when
        YUNSHU_REALTIME_VAD=silero, else an RMS-energy heuristic. Fires
        speech_started/speech_stopped events at transitions.

        Args:
            audio_chunk: Raw PCM bytes (16-bit signed, mono, at the input rate).
        """
        turn_detection = self.session.turn_detection
        threshold = turn_detection.get("threshold", 0.5)
        silence_duration_ms = turn_detection.get("silence_duration_ms", 500)

        num_samples = len(audio_chunk) // 2
        if num_samples == 0:
            return

        # Decide speech vs silence. Silero gives a real speech PROBABILITY, so the
        # OpenAI `threshold` (default 0.5) is used directly. The energy fallback has
        # to map it onto normalized RMS (speech ~0.03-0.1, silence below) — a 0.5
        # direct compare against RMS would never fire, so gate at threshold*0.05.
        if _silero_vad_enabled():
            # Silero's first call downloads/loads the model and every feed runs MLX evals:
            # both belong on the engine's single MLX thread, not on the event loop.
            _silero_prob = await _run_on_mlx(self._silero_speech_prob, audio_chunk)
        else:
            _silero_prob = self._silero_speech_prob(audio_chunk)
        if _silero_prob is not None:
            speech = _silero_prob >= threshold
        else:
            import struct

            samples = struct.unpack(f"<{num_samples}h", audio_chunk[: num_samples * 2])
            rms = (sum(s * s for s in samples) / num_samples) ** 0.5
            speech = min(1.0, rms / 32768.0) >= threshold * 0.05

        # Offset before this chunk was appended (buffer was extended in caller)
        _pre_offset = len(self._audio_buffer) - len(audio_chunk)

        # Bytes per millisecond of the BUFFERED PCM16. g711 is decoded to 16-bit PCM
        # but stays 8 kHz (16 B/ms); native pcm16 is 24 kHz (48 B/ms). Hardcoding //48
        # made g711 speech_started/stopped report ms 3× too small (wrong client trims).
        _in_fmt = str(
            getattr(self.session, "input_audio_format", "pcm16") or "pcm16"
        ).lower()
        _bytes_per_ms = 16 if "g711" in _in_fmt else 48

        if speech:
            # Speech detected
            if not self._vad_speaking:
                self._vad_speaking = True
                self._vad_speech_start_offset = _pre_offset
                self._vad_silence_bytes = 0
                self._vad_speech_bytes = 0
                self._barge_in_fired = False
                self._cancel_idle_timer()
                if self._pending_user_item_id is None:
                    self._pending_user_item_id = f"item_{uuid.uuid4().hex[:8]}"
                await self.send_event(
                    _event(
                        RealtimeEvent.INPUT_AUDIO_BUFFER_SPEECH_STARTED,
                        audio_start_ms=(self._audio_origin + _pre_offset)
                        // _bytes_per_ms,
                        item_id=self._pending_user_item_id,
                    )
                )
            # silence_duration_ms is a CONTIGUOUS window: speech resuming mid-utterance
            # restarts it, or short pauses would add up and end the turn early.
            self._vad_silence_bytes = 0
            # Barge-in. If the assistant is mid-response when the user speaks, INTERRUPT
            # it (cancel + response.done status=cancelled) so the user isn't talked over,
            # AND _auto_commit_and_respond (fired on the following speech_stopped) then
            # actually generates a reply — it bails out while a response is still active,
            # which previously dropped the barged-in turn entirely. Debounced on SUSTAINED
            # speech (barge_in_min_ms, default 120 ms) so a one-window noise blip / cough
            # can't kill a reply; fired at most once per utterance.
            self._vad_speech_bytes += len(audio_chunk)
            _barge_in_min_ms = turn_detection.get("barge_in_min_ms", 120)
            if (
                turn_detection.get("interrupt_response", True)
                and not self._barge_in_fired
                and self._vad_speech_bytes / _bytes_per_ms >= _barge_in_min_ms
                and self._active_response is not None
                and not self._active_response.done()
            ):
                self._barge_in_fired = True
                await self._handle_response_cancel({})
        else:
            # Silence detected
            if self._vad_speaking:
                # measure the silence window in AUDIO time (accumulated silent
                # bytes / _bytes_per_ms), NOT wall-clock. The old time.monotonic() basis made
                # turn-end detection depend on network DELIVERY rather than audio content: a
                # faster-than-realtime bulk/catch-up upload fired speech_stopped very late or
                # never, and jittery/sparse delivery fired it early, truncating the user
                # mid-pause. OpenAI server_vad measures the silence window in audio time.
                self._vad_silence_bytes += len(audio_chunk)
                if self._vad_silence_bytes / _bytes_per_ms >= silence_duration_ms:
                    # Silence duration (of actual audio) exceeded threshold — speech ended
                    self._vad_speaking = False
                    # audio_end_ms marks the END of speech (= the start of the
                    # trailing silence), which clients use to trim the committed audio.
                    # _pre_offset is the CURRENT position (start of the final silent
                    # chunk) — ~silence_duration_ms LATER than speech actually ended, so
                    # reporting it over-trims by the whole silence window. Back up by the
                    # accumulated silence (which includes this chunk, added just above) to
                    # the true speech-end offset. Capture BEFORE the reset below.
                    _speech_end = max(
                        0,
                        self._audio_origin
                        + _pre_offset
                        + len(audio_chunk)
                        - self._vad_silence_bytes,
                    )
                    self._vad_silence_bytes = 0
                    await self.send_event(
                        _event(
                            RealtimeEvent.INPUT_AUDIO_BUFFER_SPEECH_STOPPED,
                            audio_end_ms=_speech_end // _bytes_per_ms,
                            item_id=self._pending_user_item_id,
                        )
                    )
                    # Auto-commit and trigger response (OpenAI behavior with server_vad);
                    # in the lane so the ASR does not stall the receive loop.
                    if self._active_response is None or self._active_response.done():
                        snap = self._take_commit_snapshot(vad_trim=True)
                        self._lane_run(
                            self._auto_commit_and_respond(
                                snap,
                                respond=turn_detection.get("create_response", True),
                            )
                        )
            else:
                self._vad_silence_bytes = 0

    def _take_commit_snapshot(self, *, vad_trim: bool = False) -> tuple[bytes, str]:
        """Take the audio a commit transcribes, at the moment the commit happens.

        The ASR runs later in the ordered lane; the buffer must be cut when the commit (or
        the VAD speech_stopped) arrives, or the idle-silence trim and audio appended
        meanwhile would change what gets transcribed (an utterance trimmed to its last
        pre-roll, two utterances merged, commit + clear turned into commit_empty).
        Returns ``(audio, user_item_id)``; empty audio leaves the buffer untouched.
        """
        audio_data = bytes(self._audio_buffer)
        if not audio_data:
            return b"", ""
        # (R6): on a VAD auto-commit, drop the leading idle/pre-speech audio
        # (keeping prefix_padding_ms before speech start) — prefix_padding_ms was
        # recorded but never applied, so seconds of accumulated silence were sent to
        # ASR every turn, degrading transcription. Manual commits keep the full buffer.
        _ss = getattr(self, "_vad_speech_start_offset", 0)
        if vad_trim and _ss > 0:
            _td = self.session.turn_detection or {}
            _pad_ms = int(_td.get("prefix_padding_ms", 300))
            _in_fmt = str(
                getattr(self.session, "input_audio_format", "pcm16") or "pcm16"
            ).lower()
            _sr = 8000 if "g711" in _in_fmt else 24000
            _pad_bytes = int(_pad_ms / 1000 * _sr) * 2  # 16-bit PCM
            _start = max(0, _ss - _pad_bytes)
            if 0 < _start < len(audio_data):
                audio_data = audio_data[_start:]

        # Consume the buffer NOW: audio appended while the ASR runs belongs to the next
        # turn. Reset VAD state too (like the clear handler): a stale
        # _vad_speaking/_vad_silence_bytes could let the next quiet append immediately
        # satisfy the aged silence counter -> a phantom speech_stopped + auto-response on
        # a near-empty buffer, and the speech-start offset would mislead the next
        # prefix-padding trim (R6).
        self._drop_audio()
        self._vad_speaking = False
        self._vad_silence_bytes = 0
        self._vad_speech_start_offset = 0
        self._reset_silero()

        # The user item this audio becomes: the id the VAD events already announced (or a
        # fresh one for a manual commit); the item created after the ASR reuses it.
        _user_item_id = self._pending_user_item_id or f"item_{uuid.uuid4().hex[:8]}"
        self._pending_user_item_id = None
        return audio_data, _user_item_id

    async def _handle_input_audio_buffer_commit(
        self, event: dict, *, vad_trim: bool = False
    ) -> bool:
        """Handle input_audio_buffer.commit — finalize and transcribe audio.

                Sends the accumulated audio buffer through ASR, then adds the
                transcribed text as a user conversation item. ``vad_trim`` (server_vad
                auto-commit only) trims leading pre-speech silence to ~prefix_padding_ms
                before the VAD-detected speech start.

                Returns True iff a user conversation item was actually created (non-empty
                transcript). The server_vad auto-commit path gates the auto-response on this
                so a VAD false-trigger (noise/breath → empty transcript) or a missing ASR
                engine does NOT fire a phantom response that re-answers the previous turn
        .
        """
        snap = event.pop("_snapshot", None) if isinstance(event, dict) else None
        if snap is None:
            snap = self._take_commit_snapshot(vad_trim=vad_trim)
        audio_data, _user_item_id = snap
        if not audio_data:
            # a MANUAL commit of an empty buffer must return the OpenAI
            # protocol error so the client isn't left hanging with no terminal
            # event. A server_vad auto-commit (vad_trim) on empty stays silent.
            if not vad_trim:
                await self.send_event(
                    _event(
                        RealtimeEvent.ERROR,
                        error={
                            "type": "invalid_request_error",
                            "code": "input_audio_buffer_commit_empty",
                            "message": "Cannot commit an empty input audio buffer.",
                        },
                    )
                )
            return False
        _prev_item_id = (
            self.conversation.items[-1].item_id if self.conversation.items else None
        )
        await self.send_event(
            _event(
                RealtimeEvent.INPUT_AUDIO_BUFFER_COMMITTED,
                item_id=_user_item_id,
                previous_item_id=_prev_item_id,
            )
        )

        # Native-omni realtime feeds the user's RAW PCM straight to the omni model
        # (true speech-in, no ASR cascade). Stash the committed audio (post VAD-trim)
        # + its sample rate; _generate_response_omni consumes it. ASR below still runs
        # for the displayed transcript / history. Only stash when omni is enabled so the
        # cascade path never holds extra audio refs.
        if _omni_realtime_active():
            _omni_in_fmt = str(
                getattr(self.session, "input_audio_format", "pcm16") or "pcm16"
            ).lower()
            self._last_user_audio = (
                audio_data,
                8000 if "g711" in _omni_in_fmt else 24000,
            )

        # Transcribe via ASR engine
        tmp_path = None
        _item_created = False
        try:
            import os
            import tempfile

            # Convert raw PCM to WAV for ASR engine
            import wave

            from ..engine import get_model_manager

            fd, tmp_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)  # Close raw fd so wave.open can write to the path
            # the sample RATE depends on the negotiated input format. g711
            # (μ-law/A-law) is 8 kHz by definition; pcm16 is 24 kHz. audio_data was
            # already decoded to PCM16, but writing 8 kHz g711 samples as 24 kHz made
            # ASR transcribe 3×-sped/garbled audio (and skewed the VAD ms math).
            _in_fmt = str(
                getattr(self.session, "input_audio_format", "pcm16") or "pcm16"
            ).lower()
            _in_sr = 8000 if "g711" in _in_fmt else 24000
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(_in_sr)
                wf.writeframes(bytes(audio_data))

            manager = get_model_manager()
            asr_found = False
            if manager is not None:
                # input_audio_transcription.model picks the loaded ASR model (else the
                # first one); .language goes to engines that take a language hint.
                _tr = self.session.input_audio_transcription or {}
                _want = _tr.get("model")
                _entries = sorted(
                    manager.list_entries(),
                    key=lambda e: bool(_want) and getattr(e, "model_id", None) != _want,
                )
                for entry in _entries:
                    if entry.is_loaded and hasattr(entry.engine, "transcribe"):
                        asr_found = True
                        _kw = {}
                        if _tr.get("language") and _accepts_language(
                            entry.engine.transcribe
                        ):
                            _kw["language"] = _tr["language"]
                        transcript = await entry.engine.transcribe(tmp_path, **_kw)
                        text = (
                            transcript.get("text", "")
                            if isinstance(transcript, dict)
                            else str(transcript)
                        )
                        if text:
                            item = ConversationItem(
                                item_id=_user_item_id,
                                item_type="message",
                                role="user",
                                content=[{"type": "text", "text": text}],
                            )
                            self.conversation.add_item(item)
                            _item_created = True
                            await self.send_event(
                                _event(
                                    "conversation.item.created",
                                    item=item.to_dict(),
                                )
                            )
                            await self.send_event(
                                _event(
                                    RealtimeEvent.CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_COMPLETED,
                                    item_id=item.item_id,
                                    content_index=0,
                                    transcript=text,
                                )
                            )
                        break
            if not asr_found and not _omni_realtime_active():
                # No transcribe-capable engine loaded — emit an error event so
                # the client knows the audio buffer was committed but cannot be
                # transcribed.
                await self.send_event(
                    _event(
                        "error",
                        error={
                            "type": "invalid_request_error",
                            "code": "no_asr_engine",
                            "message": "No ASR engine available — load an ASR-capable model first",
                        },
                    )
                )
            elif not asr_found:
                # Native-omni realtime: the unified model consumes the RAW user
                # audio (already stashed above). A separate ASR engine is OPTIONAL
                # here. The user turn is announced as an audio item (OpenAI: a null
                # transcript), and when the session asked for input transcription the
                # Thinker that hears the audio also writes the words down, delivered
                # later as input_audio_transcription.completed.
                await self._announce_omni_user_audio(
                    _user_item_id, _prev_item_id, audio_data
                )
                _item_created = True
        except Exception as e:
            logger.error(f"ASR error in realtime session: {e}", exc_info=True)
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)

        return _item_created

    async def _announce_omni_user_audio(
        self, item_id: str, previous_item_id: str | None, pcm: bytes
    ) -> None:
        """Native-omni speech-in: the user's audio turn as a conversation item (transcript null), and the Thinker's
        transcript of it as a background task when ``input_audio_transcription`` is configured."""
        item = ConversationItem(
            item_id=item_id,
            item_type="message",
            role="user",
            content=[{"type": "input_audio", "transcript": None}],
        )
        item.status = "completed"
        self.conversation.add_item(item)
        await self.send_event(
            _event(
                "conversation.item.created",
                previous_item_id=previous_item_id,
                item=item.to_dict(),
            )
        )
        if self.session.input_audio_transcription is None:
            return
        rate = (
            8000
            if "g711" in str(getattr(self.session, "input_audio_format", "")).lower()
            else 24000
        )
        task = asyncio.create_task(self._omni_transcribe(item, bytes(pcm), rate))
        tasks = self.__dict__.setdefault("_lane_tasks", set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def _omni_transcribe(
        self, item: ConversationItem, pcm: bytes, rate: int
    ) -> None:
        """The words of one committed audio turn from the omni Thinker, as the transcription events of the spec."""
        path: str | None = None
        try:
            from .omni import _get_omni_engine

            path = _write_pcm16_wav(pcm, rate)
            text = await _get_omni_engine().transcribe(path)
            if not text:
                return
            for part in item.content:
                if isinstance(part, dict) and part.get("type") == "input_audio":
                    part["transcript"] = text
            await self.send_event(
                _event(
                    RealtimeEvent.CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_COMPLETED,
                    item_id=item.item_id,
                    content_index=0,
                    transcript=text,
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - a failed transcript must not end the session
            logger.warning("omni input transcription failed: %s", e, exc_info=True)
            await self.send_event(
                _event(
                    "conversation.item.input_audio_transcription.failed",
                    item_id=item.item_id,
                    content_index=0,
                    error={
                        "type": "server_error",
                        "code": "transcription_failed",
                        "message": str(e)[:200],
                    },
                )
            )
        finally:
            if path is not None:
                import os

                with contextlib.suppress(OSError):
                    os.unlink(path)

    async def _handle_output_audio_buffer_clear(self, event: dict) -> None:
        """``output_audio_buffer.clear``: cut the audio of the response being spoken (the
        response is cancelled, as on a barge-in); a no-op when nothing is playing."""
        if self._active_response is not None and not self._active_response.done():
            await self._handle_response_cancel({})

    def _denoise(self, chunk: bytes) -> bytes:
        """Apply the session's ``noise_reduction`` to a decoded PCM16 input chunk."""
        nr = getattr(self.session, "input_audio_noise_reduction", None)
        kind = nr.get("type") if isinstance(nr, dict) else None
        if not kind:
            self._denoiser = None
            return chunk
        rate = 8000 if "g711" in str(self.session.input_audio_format) else 24000
        if self._denoiser is None or self._denoiser_key != (kind, rate):
            from ..realtime_dsp import NoiseReducer

            self._denoiser = NoiseReducer(kind, rate)
            self._denoiser_key = (kind, rate)
        return self._denoiser.process(chunk)

    async def _handle_input_audio_buffer_clear(self, event: dict) -> None:
        """Handle input_audio_buffer.clear — discard audio buffer without processing."""
        self._drop_audio()
        self._vad_speaking = False
        self._vad_silence_bytes = 0
        self._pending_user_item_id = None
        self._reset_silero()
        await self.send_event(_event("input_audio_buffer.cleared"))

    async def _auto_commit_and_respond(
        self, snapshot: tuple | None = None, *, respond: bool = True
    ) -> None:
        """Auto-commit audio buffer and trigger response (server_vad mode).

        Called when VAD detects speech has ended. Commits the accumulated audio
        buffer (transcribes via ASR), then creates a response automatically.
        Matches OpenAI Realtime API behavior when turn_detection type is server_vad.

        The response availability check happens BEFORE committing the buffer so
        that audio data is not lost if a response is already in progress.
        """
        # Check response availability first — if a response is already running,
        # do NOT commit the buffer (audio would be lost with no response generated).
        if snapshot is None and (
            self._active_response is not None and not self._active_response.done()
        ):
            return
        # only fire the auto-response when the commit actually produced a user
        # item. A VAD false-trigger (noise/breath → empty transcript) or a missing ASR engine
        # creates no item; responding anyway would re-answer the PREVIOUS user turn (the new
        # "turn" is invisible to the model) or burn a full generation on a misconfigured
        # server. OpenAI emits response.created only after a real conversation.item.created.
        event: dict = {"type": "input_audio_buffer.commit"}
        if snapshot is not None:
            event["_snapshot"] = snapshot
        created = await self._handle_input_audio_buffer_commit(event, vad_trim=True)
        # Native speech-to-speech produces NO conversation item — the raw PCM is fed
        # straight to the omni model (no ASR transcript), so `created` is False even
        # though a real spoken turn just happened. Without firing on the stashed audio,
        # an omni-only server (the flagship config, no separate ASR) would never
        # auto-respond under server_vad — the user speaks, VAD ends the turn, silence.
        _has_omni_audio = (
            _omni_realtime_active()
            and self._last_user_audio is not None
            and len(self._last_user_audio[0]) > 0
        )
        if (
            respond
            and self._secret_kind != "transcription"
            and (created or _has_omni_audio)
        ):
            # R9: a response the client (or the idle timer) started while the ASR ran must not turn this
            # transcribed turn into a "Response already in progress" error and no answer: the turn is queued
            # behind it (the lane is ordered, so later turns wait too). A response that starts again before
            # this one is admitted is waited for as well.
            while (
                self._active_response is not None and not self._active_response.done()
            ):
                await asyncio.wait({self._active_response})
            await self._handle_response_create(
                {"type": "response.create", "response": {}}
            )

    def _items_from_input(self, input_items: list) -> list:
        """``response.create.input``: conversation items (or ``item_reference``s to items
        already in the conversation) that make up this response's context."""
        items: list = []
        for data in input_items:
            if not isinstance(data, dict):
                continue
            if data.get("type") == "item_reference":
                ref = self.conversation.get_item(data.get("id", ""))
                if ref is not None:
                    items.append(ref)
                continue
            items.append(
                ConversationItem(
                    item_id=data.get("id") or f"item_{uuid.uuid4().hex[:24]}",
                    item_type=data.get("type", "message"),
                    role=data.get("role"),
                    content=data.get("content", []),
                    call_id=data.get("call_id"),
                    name=data.get("name"),
                    arguments=data.get("arguments"),
                    output=data.get("output"),
                )
            )
        return items

    def _build_messages(
        self,
        instructions_override: str | None = None,
        input_items: list | None = None,
    ) -> list[dict]:
        """Build messages list from conversation items.

        ``input_items`` (``response.create.input``) replaces the conversation as this
        response's context; an empty list clears it.

        ``instructions_override`` lets a per-response
        ``response.create`` carry its own ``instructions`` (a documented OpenAI
        Realtime feature, e.g. "answer in one word" for just this turn) instead
        of always using the session-level instructions.
        """
        messages = []
        # Prepend instructions as system message — per-response override wins.
        session_cfg = getattr(self, "session", None)
        _instr = instructions_override
        if _instr is None and session_cfg:
            _instr = getattr(session_cfg, "instructions", "")
        if _instr:
            messages.append({"role": "system", "content": _instr})
        source = (
            self._items_from_input(input_items)
            if input_items is not None
            else self.conversation.items
        )
        for item in source:
            # feed function calls + tool RESULTS back to the model (they were
            # dropped, so tool calling over realtime never saw its results). Map the
            # OpenAI-Realtime item types to chat-template messages.
            if item.item_type == "function_call":
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": item.call_id or item.item_id,
                                "type": "function",
                                "function": {
                                    "name": item.name or "",
                                    "arguments": item.arguments or "{}",
                                },
                            }
                        ],
                    }
                )
                continue
            if item.item_type == "function_call_output":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item.call_id or "",
                        "content": item.output if item.output is not None else "",
                    }
                )
                continue
            if item.item_type != "message" or not item.role:
                continue
            text_parts = []
            for content in item.content:
                if isinstance(content, dict):
                    # OpenAI Realtime API uses "input_text" for user content
                    # and "text" for assistant content. Accept both.
                    if content.get("type") in ("text", "input_text", "output_text"):
                        text_parts.append(content.get("text", ""))
                    # Audio transcript fallback (when transcription available)
                    elif content.get("type") in (
                        "input_audio",
                        "audio",
                        "output_audio",
                    ):
                        if content.get("transcript"):
                            text_parts.append(content["transcript"])
                elif isinstance(content, str):
                    text_parts.append(content)
            if text_parts:
                messages.append(
                    {
                        "role": item.role,
                        "content": "\n".join(text_parts),
                    }
                )
        return messages

    def _resolve_engine(self):
        """Resolve the inference engine for this session."""
        from ..engine import get_engine, get_model_manager

        initial_engine = getattr(self, "_initial_engine", None)
        if initial_engine is not None and self.session.model == self._initial_model:
            return initial_engine

        # Try multi-model
        manager = get_model_manager()
        if manager is not None:
            # If session has a specific model set, prefer matching engine
            if self.session.model and self.session.model != "default":
                for entry in manager.list_entries():
                    if entry.is_loaded and entry.engine is not None:
                        if getattr(entry, "model_id", None) == self.session.model:
                            return entry.engine
                # An explicit model must never silently use a different loaded model.
                return None
            # Fall back to the first loaded CHAT engine: an ASR / TTS model loaded beside it (the
            # voice cascade) has no generate_stream and must never answer the conversation
            for entry in manager.list_entries():
                eng = entry.engine
                if (
                    entry.is_loaded
                    and eng is not None
                    and (hasattr(eng, "generate_stream") or hasattr(eng, "stream_chat"))
                ):
                    return eng

        # Single engine
        engine = get_engine()
        if engine and engine.is_loaded:
            return engine

        return None


# ── Event dispatch ──

# Events that read or extend the conversation: while a commit is still transcribing they
# queue behind it (the user item must exist before a response.create answers it).
_AFTER_COMMIT_EVENTS = frozenset(
    {
        "response.create",
        "conversation.item.create",
        "conversation.item.delete",
        "conversation.item.truncate",
    }
)

_EVENT_HANDLERS = {
    "session.update": RealtimeSession._handle_session_update,
    "conversation.item.create": RealtimeSession._handle_conversation_item_create,
    "conversation.item.delete": RealtimeSession._handle_conversation_item_delete,
    "conversation.item.truncate": RealtimeSession._handle_conversation_item_truncate,
    "response.create": RealtimeSession._handle_response_create,
    "response.cancel": RealtimeSession._handle_response_cancel,
    "input_audio_buffer.append": RealtimeSession._handle_input_audio_buffer_append,
    "input_audio_buffer.commit": RealtimeSession._handle_input_audio_buffer_commit,
    "input_audio_buffer.clear": RealtimeSession._handle_input_audio_buffer_clear,
    "output_audio_buffer.clear": RealtimeSession._handle_output_audio_buffer_clear,
}


# ── WebSocket endpoint ──


class SessionBindError(Exception):
    """The session's model cannot be served: ``error`` is the realtime error body, ``status`` the HTTP status
    (WebRTC), ``close_code`` the WebSocket close code."""

    def __init__(self, error: dict, *, status: int, close_code: int):
        super().__init__(error.get("message"))
        self.error, self.status, self.close_code = error, status, close_code


class SessionBinding:
    """Who a realtime session runs as and on what, resolved once for a WebSocket upgrade or a WebRTC call."""

    def __init__(self, *, key_id, kind, secret, model, engine):
        self.key_id, self.kind, self.secret = key_id, kind, secret
        self.model, self.engine = model, engine

    def apply(self, session: RealtimeSession) -> None:
        session._key_id = self.key_id
        if self.kind is not None:
            session._secret_kind = self.kind
        if self.secret is not None:
            session.session.update(
                {k: v for k, v in self.secret.config.items() if k != "model"}
            )
            session.session.id = self.secret.session_id
        if self.model:
            session.session.model = self.model
            # Keep the resolved alias as well as the requested session name.
            session._initial_engine = self.engine
            session._initial_model = self.model


async def resolve_binding(*, principal, secret, model, intent) -> SessionBinding:
    """Key identity (for per-key quotas), session kind, and the model engine (loaded on demand) of a new session."""
    key_id = (
        principal.key_id
        if secret is None and principal is not None
        else getattr(secret, "key_id", None)
    )
    kind = None
    if secret is None and intent == "transcription":
        kind = "transcription"
    if secret is not None:
        kind = secret.kind
        model = model or secret.config.get("model")
    engine = None
    if model:
        from ..engine import get_engine, get_engine_for_model

        try:
            engine = get_engine()
            # Single-model HTTP routes accept the loaded model under any client name.
            if engine is None or not engine.is_loaded:
                engine = await get_engine_for_model(model)
        except KeyError:
            raise SessionBindError(
                {
                    "type": "invalid_request_error",
                    "code": "model_not_found",
                    "message": f"Model '{model}' not found",
                    "param": "model",
                },
                status=404,
                close_code=1008,
            ) from None
        except Exception:
            logger.exception("Realtime model load failed for %s", model)
            raise SessionBindError(
                {
                    "type": "server_error",
                    "code": "model_load_failed",
                    "message": f"Model '{model}' failed to load",
                    "param": "model",
                },
                status=500,
                close_code=1011,
            ) from None
    return SessionBinding(
        key_id=key_id, kind=kind, secret=secret, model=model, engine=engine
    )


@router.websocket("/v1/realtime")
@router.websocket("/realtime")
async def realtime_endpoint(ws: WebSocket):
    """OpenAI Realtime API WebSocket endpoint.

    ``/v1/realtime`` speaks the GA schema (what ``openai`` SDK ``client.realtime``
    sends: no beta header) and the beta schema when ``OpenAI-Beta: realtime=v1``
    is present; the legacy ``/realtime`` path is always beta. ``?model=`` picks
    the session model. Origin and bearer checks run *before* the upgrade, so a
    rejected client sees an HTTP 403 handshake failure like on api.openai.com.
    """
    if not auth_guard.ws_origin_allowed(ws):
        await ws.close(code=1008)
        return

    from yunshu_gateway.security import key_store

    auth_token = settings.get("YUNSHU_AUTH_TOKEN")
    secret = None
    principal = None
    if (auth_token or key_store.get_store().has_keys()) and not settings.get_bool(
        "YUNSHU_AUTH_DISABLED"
    ):
        token = auth_guard.ws_credential(ws)
        # A static token or an API key with inference rights, else an ephemeral realtime secret.
        principal = key_store.principal_for(token, auth_token)
        if principal is None or not ({"infer", "admin"} & principal.scopes):
            secret = realtime_secrets.lookup(token)
            if secret is None:
                await ws.close(code=1008)
                return

    await ws.accept(subprotocol=auth_guard.ws_accept_subprotocol(ws, "realtime"))

    legacy = ws.scope.get("path", "").rstrip("/") == "/realtime"
    dialect = "beta" if legacy or realtime_ga.wants_beta(ws.headers) else "ga"
    session = RealtimeSession(ws, dialect=dialect)
    if secret is None:
        # An ephemeral secret presented where no static token is configured still applies its session.
        h = auth_guard.ws_credential(ws)
        secret = realtime_secrets.lookup(h)
    try:
        binding = await resolve_binding(
            principal=principal,
            secret=secret,
            model=ws.query_params.get("model"),
            intent=ws.query_params.get("intent"),
        )
    except SessionBindError as exc:
        await ws.send_json(_event("error", error=exc.error))
        await ws.close(code=exc.close_code)
        return
    binding.apply(session)
    await session.run()
