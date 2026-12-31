"""Realtime session configuration and its defaults."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from typing import Any, cast

from yunshu_engine import settings

from . import voice as voices

logger = logging.getLogger(__name__)


# bound the per-connection input audio buffer. It is only drained by
# commit/clear/auto-commit, so a client that streams input_audio_buffer.append forever
# WITHOUT committing (legal when turn_detection is null) — or speaks continuously so
# server-VAD never hits the silence window — grows it without limit (and g711 input is
# 2x-amplified on decode). Any can_infer key can reach the WS, making this a memory-
# growth/DoS vector (the 36GB-Mac SIGABRT class). Default ~10MB ≈ 3.5 min @ 24kHz/16-bit
# — generous for a real utterance, bounded against runaway. Configurable.
def _max_input_audio_bytes() -> int:
    return cast(int, settings.get("YUNSHU_REALTIME_MAX_INPUT_AUDIO_BYTES"))


_OPENAI_STD_VOICES = {
    "alloy",
    "echo",
    "shimmer",
    "ash",
    "ballad",
    "coral",
    "sage",
    "verse",
    "marin",
    "cedar",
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
        from yunshu_engine.omni_engine import is_valid_speaker

        return is_valid_speaker(v)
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
    return cast(int, settings.get("YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS"))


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


#: what a session says about itself; a client that sends its session back changes nothing with these
FACTS = ("x_yunshu_model", "x_yunshu_voices", "x_yunshu_duplex")


class Ask:
    """A question put to the session that owns a config: a copy of the config (made to try an update) asks the same
    session, and the session itself is not copied with it."""

    def __init__(self, question: Callable[[], Any]) -> None:
        self.question = question

    def __call__(self) -> Any:
        return self.question()

    def __deepcopy__(self, memo: dict) -> Ask:
        return self


class SessionConfig:
    """Mutable session state for a realtime connection."""

    # Supported audio formats
    SUPPORTED_AUDIO_FORMATS = {"pcm16", "g711_ulaw", "g711_alaw"}

    def __init__(self):
        self.id = f"sess_{uuid.uuid4().hex[:16]}"
        self.model = "default"
        self.modalities = ["text"]
        self.voice = Voice.ALLOY
        # which speech model speaks (None: the first loaded one)
        self.x_yunshu_speech_model: str | None = None
        # set by the session: the speaking model's own voice names, and what the session says about its models
        self.extra_voices: Callable[[], Any] = tuple
        self.facts: Callable[[], dict] = dict
        self.duplex = False
        self.duplex_voices: list[str] = []
        self.duplex_context_tokens = 32768
        self.duplex_speak_threshold: float | None = None
        self.duplex_input_rate = (
            24000  # OpenAI's pcm16; a GA client may declare another
        )
        # auto / direct / transcript; None takes YUNSHU_REALTIME_AUDIO_INPUT
        self.input_audio_mode: str | None = None
        self.speed = 1.0  # spoken-reply speed, GA audio.output.speed
        self.input_audio_format = "pcm16"
        self.output_audio_format = "pcm16"
        self.turn_detection = _default_turn_detection()
        # {"type": "near_field" | "far_field"} or None: input noise reduction before VAD / ASR.
        self.input_audio_noise_reduction: dict | None = None
        # "auto" (None), "disabled" or {"type": "retention_ratio", ...}: a prompt past the window.
        self.truncation: str | dict | None = None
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
        # extra samplers (llama.cpp names, request_common.RequestCommon bounds); None = off
        for _k in self.EXTRA_SAMPLERS:
            setattr(self, _k, None)
        self.enable_thinking = False
        self.seed: int | None = None
        self.last_errors: list[tuple[str, str]] = []

    # The session fields a client may set. An explicit list, not ``hasattr``: that also matched methods
    # (``update``, ``to_dict``) and internals (``id``, ``_explicit_sampling``), so one ``session.update``
    # could wedge the whole connection.
    # fields of the OpenAI session object that change nothing here: a client that sends its session back, or sets
    # tracing, gets no error for them
    REFERENCE_ONLY = frozenset(
        {
            "id",
            "object",
            "type",
            "expires_at",
            "client_secret",
            "include",
            "prompt",
            "tracing",
            "audio",
            "output_modalities",
            *FACTS,
        }
    )
    UPDATABLE = frozenset(
        {
            "model",
            "modalities",
            "voice",
            "x_yunshu_speech_model",
            "speed",
            "input_audio_format",
            "output_audio_format",
            "turn_detection",
            "input_audio_noise_reduction",
            "truncation",
            "input_audio_transcription",
            "input_audio_mode",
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
            "typical_p",
            "mirostat",
            "mirostat_tau",
            "mirostat_eta",
            "dry_multiplier",
            "dry_base",
            "dry_allowed_length",
            "dry_sequence_breakers",
        }
    )
    EXTRA_SAMPLERS = (
        "typical_p",
        "mirostat",
        "mirostat_tau",
        "mirostat_eta",
        "dry_multiplier",
        "dry_base",
        "dry_allowed_length",
        "dry_sequence_breakers",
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
        if td_type is not None and td_type not in ("server_vad", "semantic_vad"):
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
        elif key == "input_audio_mode":
            if value is not None and value not in ("auto", "direct", "transcript"):
                return None, "input_audio_mode must be auto, direct or transcript"
        elif key == "voice":
            value = voices.voice_id(value)
            if self.__dict__.get("duplex"):
                if (
                    not isinstance(value, str)
                    or value.lower() not in self.duplex_voices
                ):
                    return None, f"unsupported local duplex voice {value!r}"
                return value.lower(), None
            # a saved voice's existence and owner are checked by the session
            if not (
                voices.is_saved(value)
                or _is_valid_realtime_voice(value)
                or value in self.extra_voices()
            ):
                return None, f"unsupported voice {value!r}"
        elif key == "x_yunshu_speech_model":
            if value is not None and not (isinstance(value, str) and value):
                return None, "x_yunshu_speech_model must be a model id or null"
        elif key == "speed":
            if not self._is_number(value, 0.25, 1.5):
                return None, "speed must be a number in [0.25, 1.5]"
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
            from ..realtime.dsp import supported

            if value is not None and not (
                isinstance(value, dict) and supported(value.get("type"))
            ):
                return None, "unsupported input_audio_noise_reduction"
        elif key == "truncation":
            ratio = value.get("retention_ratio") if isinstance(value, dict) else None
            if value not in (None, "auto", "disabled") and not (
                isinstance(ratio, (int, float)) and 0 < ratio <= 1
            ):
                return (
                    None,
                    "truncation must be auto, disabled or a retention_ratio object",
                )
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
            sentinel: Any = object()
            coerced = _coerce_max_response_tokens(value, sentinel)
            if coerced is sentinel:
                return None, "max_response_output_tokens must be an integer or 'inf'"
            return coerced, None
        elif key in self._SAMPLING:
            if not self._is_number(value):
                return None, f"{key} must be a number"
            from ..wire.sampling_bounds import SamplingRefusedError, check

            try:  # the same bounds the HTTP request model declares
                return check({key: value}).get(key), None
            except SamplingRefusedError as refused:
                return None, refused.message
        elif key in self.EXTRA_SAMPLERS:
            if value is None:
                return None, None
            from pydantic import ValidationError

            from ..request_common import RequestCommon

            try:  # one source of truth for the bounds: the HTTP request model
                RequestCommon.model_validate({key: value})
            except ValidationError as e:
                return None, f"{key}: {e.errors()[0]['msg']}"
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
        listed in ``self.last_errors`` as ``(field, reason)``."""
        changed = []
        self.last_errors = []
        if not isinstance(data, dict):
            self.last_errors.append(("session", "session must be an object"))
            return changed
        for key, value in data.items():
            if key not in self.UPDATABLE:
                if key not in self.REFERENCE_ONLY:
                    self.last_errors.append((key, "unknown field"))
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
            **(
                {
                    "x_yunshu_duplex": {
                        "input_sample_rate": self.duplex_input_rate,
                        "output_sample_rate": 24000,
                        "step_ms": 1000,
                        "context_tokens": self.duplex_context_tokens,
                        "voices": self.duplex_voices,
                        "speak_threshold": self.duplex_speak_threshold,
                        # what a client names to get captions of the person, written by a speech recognition beside
                        "captions": "input_audio_transcription.model",
                    }
                }
                if self.__dict__.get("duplex")
                else {}
            ),
            "id": self.id,
            "object": "realtime.session",
            "model": self.model,
            "modalities": self.modalities,
            "voice": self.voice,
            "speed": self.speed,
            "input_audio_format": self.input_audio_format,
            "output_audio_format": self.output_audio_format,
            "turn_detection": self.turn_detection,
            "input_audio_noise_reduction": self.input_audio_noise_reduction,
            "input_audio_transcription": self.input_audio_transcription,
            "max_response_output_tokens": self.max_response_output_tokens,
            "temperature": self.temperature,
            "tools": self.tools,
            **({"truncation": self.truncation} if self.truncation else {}),
            "instructions": self.instructions,
            **self.facts(),
        }
