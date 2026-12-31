"""One Realtime API session (OpenAI Realtime protocol over a WebSocket or WebRTC data channel): the event
handlers, the response generation (text cascade and native omni), VAD / turn detection and the audio buffers.

``routers/realtime.py`` binds a connection to a session (auth, model, key); this module is the session itself.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import json
import logging
import math
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any, cast

from fastapi import HTTPException, WebSocket, WebSocketDisconnect

from yunshu_engine import settings
from yunshu_engine.arch.formats import senses
from yunshu_engine.exceptions import MemoryError as EngineMemoryError
from yunshu_engine.memory_admission import MemoryBusyError
from yunshu_engine.model_manager import ModelType
from yunshu_engine.serving.work_scheduler import PRESENCE
from yunshu_engine.tool_format import TRUNCATED_REASONS, output_was_cut

from ..error_envelope import EngineStreamError
from ..wire.parsers import realtime as realtime_parser
from ..wire.pipeline import OutputEvents
from ..wire.request import to_engine_kwargs
from . import (
    audio_codec,
    duplex,
    events,
    executor,
    heard_audio,
    response_omni,
    response_text,
    semantic_turn,
    session_config,
    vad,
    wire_ga,
)
from . import voice as voices
from .conversation import Conversation, ConversationItem
from .events import RealtimeEvent, _ResponseCancel
from .live_transcript import LiveTurn
from .session_config import Ask, SessionConfig
from .speech_stream import SentenceFeed, heard, speakable

if TYPE_CHECKING:
    from ..registry import EngineRegistry

logger = logging.getLogger(__name__)

# Client events the reader task runs the moment they arrive instead of queueing them behind audio processing.
_URGENT_EVENTS = frozenset({"response.cancel", "output_audio_buffer.clear"})
# what a voice session sends when somebody speaks or is spoken to
_A_PERSON_IS_HERE = frozenset(
    {
        "response.audio.delta",
        "response.text.delta",  # a session that only reads its replies
        "input_audio_buffer.speech_started",
        "input_audio_buffer.committed",
    }
)

# How long a session keeps its models after its last reply or transcript: a person who comes back to a call. The lead's
# choice of 12-24, the time an agent's model is kept for (``AGENT_TURN_S``); not measured.
MODELS_IDLE_S = 600.0


def _asr_call(transcribe, path: str, kwargs: dict):
    """``call(on_text)`` for ``_transcribe_with_deltas``; a transcriber that takes no ``on_text`` gives one piece."""
    try:
        streams = "on_text" in inspect.signature(transcribe).parameters
    except (TypeError, ValueError):
        streams = False

    def call(on_text):
        return transcribe(path, **kwargs, **({"on_text": on_text} if streams else {}))

    return call


def _wav_seconds(path: str) -> float:
    import wave

    try:
        with wave.open(path, "rb") as w:
            return w.getnframes() / w.getframerate()
    except Exception:  # noqa: BLE001 - usage is informative only
        return 0.0


def _image_parts(item: Any) -> list[dict]:
    """The pictures of a conversation item, as chat content parts."""
    out: list[dict] = []
    for part in item.content:
        if not isinstance(part, dict):
            continue
        if part.get("type") not in ("input_image", "image_url", "image"):
            continue
        url = part.get("image_url") or part.get("image")
        if isinstance(url, dict):
            url = url.get("url")
        if isinstance(url, str) and url:
            out.append({"type": "image_url", "image_url": {"url": url}})
    return out


class RealtimeSession:
    """Handles a single realtime WebSocket connection."""

    # Sessions that talk now: a voice preview waits for them (routers/voice_preview.py)
    live_talks = 0

    # Audio chunk duration for streaming: 20ms at 24kHz, 16-bit mono = 960 bytes
    _AUDIO_CHUNK_BYTES = 960
    # Bytes that left the front of the input buffer so far (class default: sessions built without __init__).
    _audio_origin = 0

    # semantic_vad (Fish ATD) state; sessions built without __init__ (tests) read the class defaults.
    _semantic: semantic_turn.SemanticTurn | None = None
    _atd_lin_state: tuple | None = None
    _access: tuple[str, bool] = ("", False)  # whose stored files it may use

    # Engine/model preloaded at connect time (lazy-load handoff).
    _initial_engine: Any = None
    _initial_model: str | None = None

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
                pcm8k, self._g711_resample_remainder = audio_codec.resample_24k_to_8k(
                    pcm
                )
            else:
                # Non-24k engine: general streaming resample real_rate → 8 kHz.
                pcm8k = self._resample_pcm16_linear(
                    pcm16, in_rate, 8000, "_g711_lin_state"
                )
            import numpy as np

            n = len(pcm8k) // 2
            enc = np.frombuffer(
                audio_codec.ulaw_encode_lut()
                if fmt == "g711_ulaw"
                else audio_codec.alaw_encode_lut(),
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

    _used_at = 0.0  # the last reply or transcript
    _models_held: list[str] | tuple[()] = ()  # what the session holds
    _models_left: list[str] | tuple[()] = ()  # what it gave free while it was idle

    def __init__(self, ws: WebSocket, registry: EngineRegistry, dialect: str = "beta"):
        self.ws = ws
        self.registry = registry
        self._secret_kind = "realtime"
        # The stored key this session runs as (directly or through a secret it minted):
        # each response is admitted against its quotas and counted to it, like a request.
        self._key_id: str | None = None
        self._last_usage = (0, 0)
        # "ga": OpenAI Realtime GA schema (openai SDK client.realtime); "beta":
        # the flat schema (OpenAI-Beta: realtime=v1, and the legacy /realtime path).
        self.dialect = dialect
        self.session = SessionConfig()
        self.session.extra_voices = Ask(self._speech_voices)
        self.session.facts = Ask(self._model_facts)
        # Advertise the available output modality in session.created and session.updated.
        if dialect == "ga":
            if self._voice_available():
                self.session.modalities = ["audio"]
        self.conversation = Conversation(f"conv_{uuid.uuid4().hex[:16]}")
        self._active_response: asyncio.Task | None = None
        self._used_at = time.monotonic()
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
        # semantic_vad (Fish ATD): created on the first audio append of such a session.
        self._semantic: semantic_turn.SemanticTurn | None = None
        self._atd_lin_state: tuple | None = None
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
        self._silero_leftover: Any = None  # np.ndarray | None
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
        self._response_outputs: dict[int, dict] = {}
        self._response_pipeline: OutputEvents | None = None

    # Per-response / idle bookkeeping defaults (class level: a session built without
    # __init__ in tests, or before its first response, sees them too).
    _resp_audio: bool = (
        False  # active response speaks: content parts carry the audio shape
    )
    _resp_audio_bytes: int = 0  # encoded audio sent for the active response
    _transcript_done_for: str | None = None
    _vad_last_speech: bool = False  # Silero's verdict on the last full window
    # (response id, task): a finished reply whose audio the transport is still playing
    _draining: tuple[str | None, asyncio.Task] | None = None
    _resp_fmt: str | None = None  # its output_audio_format, when the response set one
    _resp_engine: Any = None  # writes the reply: session.model may change meanwhile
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
        if self._semantic is not None and self._semantic.hold_event(event):
            return  # a held semantic draft: released or dropped with its turn
        await self._send_unheld(event)

    async def _send_unheld(self, event: dict) -> None:
        await self._send_wire(event)
        if event.get("type") == "response.output_item.done":
            self.__dict__.setdefault("_response_outputs", {})[event["output_index"]] = (
                event["item"]
            )
        await self._observe(event)

    async def _observe(self, event: dict) -> None:
        """Session bookkeeping driven by what was just sent: rate limits, the output audio
        buffer lifecycle and the idle timeout. Never raises."""
        t = event.get("type")
        if t in _A_PERSON_IS_HERE:
            PRESENCE.spoke()  # background work keeps its steps short and lingers during a call
        if t == "response.done" or (
            t == "conversation.item.input_audio_transcription.completed"
            and (event.get("transcript") or "").strip()
        ):
            self._used_at = time.monotonic()
        if self._semantic is not None:
            self._semantic.observe(event)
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
                if self._draining is not None and self.dialect == "ga":
                    # the earlier reply's audio plays on ahead of this one: close it first
                    (rid, task), self._draining = self._draining, None
                    task.cancel()
                    await self._send_wire(
                        events._event("output_audio_buffer.stopped", response_id=rid)
                    )
                if self.dialect == "ga" and not self._obuf_started:
                    self._obuf_started = True
                    await self._send_wire(
                        events._event(
                            "output_audio_buffer.started",
                            response_id=event.get("response_id"),
                        )
                    )
            elif t == "response.audio.done":
                if self.dialect == "ga" and self._obuf_started:
                    self._obuf_started = False
                    rid = event.get("response_id")
                    if not self._obuf_cleared and self._playing_out():
                        task = asyncio.create_task(self._stopped_when_drained(rid))
                        self._draining = (rid, task)
                    else:
                        await self._send_wire(
                            events._event(
                                "output_audio_buffer.cleared"
                                if self._obuf_cleared
                                else "output_audio_buffer.stopped",
                                response_id=rid,
                            )
                        )
            elif t == "response.done":
                status = (event.get("response") or {}).get("status")
                if status == "completed":
                    self._arm_idle_timer()
        except Exception:  # noqa: BLE001
            logger.debug("realtime bookkeeping failed for %s", t, exc_info=True)

    def _playing_out(self) -> bool:
        """The transport still holds reply audio (WebRTC; a socket client buffers on its own)."""
        if getattr(type(self.ws), "audio_pending", None) is None:
            return False
        return bool(cast(Any, self.ws).audio_pending())

    async def _stopped_when_drained(self, response_id: str | None) -> None:
        await cast(Any, self.ws).drained()
        self._draining = None
        await self._send_wire(
            events._event("output_audio_buffer.stopped", response_id=response_id)
        )

    async def _cut_playback(self) -> None:
        """Drop what a finished reply has not played yet (barge-in, output_audio_buffer.clear)."""
        if self._draining is None:
            return
        (response_id, task), self._draining = self._draining, None
        task.cancel()
        cast(Any, self.ws).output.clear()
        await self._send_wire(
            events._event("output_audio_buffer.cleared", response_id=response_id)
        )

    def _drop_queued_audio(self) -> None:
        """Forget reply audio queued in the transport and not yet played (a socket client holds its own)."""
        output = getattr(self.ws, "output", None)
        if output is not None:
            output.clear()

    async def _admit_key(self) -> bool:
        """Admit one response against the session key's quotas (holding its concurrency
        slot until ``_settle_key``); on refusal send the error event and return False."""
        return await self._key_gate(
            lambda store, key_id: store.admit(store.principal_by_id(key_id))
        )

    async def _check_key(self) -> bool:
        """The key still works and has tokens left; counts nothing (a voice turn before its response)."""
        return await self._key_gate(lambda store, key_id: store.check(key_id))

    async def _key_gate(self, gate: Callable[[Any, str], None]) -> bool:
        if not self._key_id:
            return True
        from ..security import key_store
        from ..security.principal import AuthFailureError, QuotaExceededError

        try:
            gate(key_store.get_store(), self._key_id)
        except (QuotaExceededError, AuthFailureError) as exc:
            code = (
                f"{exc.which}_exceeded"
                if isinstance(exc, QuotaExceededError)
                else "invalid_api_key"
            )
            await self.send_event(
                events._event(
                    RealtimeEvent.ERROR,
                    error={
                        "type": "invalid_request_error",
                        "code": code,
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
        return events._event("rate_limits.updated", rate_limits=[requests, tokens])

    # ── idle timeout (turn_detection.idle_timeout_ms) ──

    def _cancel_idle_timer(self) -> None:
        task = self._idle_task
        # Never the running task: when the idle timer itself starts the response, cancelling
        # it here would abort that response at its next suspension.
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
        self._idle_task = None

    def _audio_bytes_per_ms(self) -> int:
        fmt = self._resp_fmt or self.session.output_audio_format
        return 8 if "g711" in str(fmt) else 48

    def _spoken_ms(self, text: str, *, complete: bool) -> int:
        """How long the reply ``text`` plays, what conversation.item.truncate cuts against: the
        audio sent. A character rate stands in when none was counted, and bounds a reply whose
        synthesis was cut (its audio covers only part of the text)."""
        estimate = sum(
            220 if "\u3040" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7af" else 70
            for c in text
        )
        sent = self._resp_audio_bytes // self._audio_bytes_per_ms()
        if sent <= 0:
            return max(1, estimate)
        return sent if complete else max(sent, estimate)

    def _arm_idle_timer(self) -> None:
        """After a completed response: idle_timeout_ms past the end of its audio playback
        without user speech, the server answers by itself (OpenAI ``idle_timeout_ms``)."""
        td = self.session.turn_detection
        idle = td.get("idle_timeout_ms") if isinstance(td, dict) else None
        if not idle or not semantic_turn.is_vad_type(td):
            return
        self._cancel_idle_timer()
        playback_s = self._resp_audio_bytes / self._audio_bytes_per_ms() / 1000.0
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
        if not semantic_turn.is_vad_type(td):
            return
        bytes_per_ms = 16 if "g711" in str(self.session.input_audio_format) else 48
        pos_ms = len(self._audio_buffer) // bytes_per_ms
        item_id = f"item_{uuid.uuid4().hex[:24]}"
        prev = self.conversation.items[-1].item_id if self.conversation.items else None
        await self.send_event(
            events._event(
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
            events._event(
                RealtimeEvent.INPUT_AUDIO_BUFFER_COMMITTED,
                previous_item_id=prev,
                item_id=item_id,
            )
        )
        await self.send_event(
            events._event(
                "conversation.item.created",
                previous_item_id=prev,
                item=item.to_dict(),
            )
        )
        await self._handle_response_create({"type": "response.create", "response": {}})

    async def _send_wire(self, event: dict) -> None:
        try:
            if self.dialect == "ga":
                for ev in wire_ga.to_ga(event, self._secret_kind):
                    await self.ws.send_json(ev)
            else:
                await self.ws.send_json(event)
        except Exception as e:
            logger.warning(f"Failed to send realtime event: {e}")
            if self.__dict__.get("_duplex") is not None:
                raise  # a vanished live client must release its persistent row

    # Lock to prevent interleaving of cancel-done events and new response events
    _send_lock: asyncio.Lock | None = None

    async def _locked_send_event(self, event: dict) -> None:
        """Send an event under the send lock to preserve ordering."""
        if self._send_lock is None:
            self._send_lock = asyncio.Lock()
        async with self._send_lock:
            await self.send_event(event)

    def _voice_available(self) -> bool:
        return (
            response_omni._omni_realtime_active(self.registry)
            or self._speech_entry() is not None
            or any(self._kind_of(name) == "TTS" for name in self._models_left)
        )

    def _kind_of(self, name: str) -> str:
        manager = self.registry.model_manager
        entry = None if manager is None else manager.get_entry(name)
        return getattr(getattr(entry, "model_type", None), "name", "")

    def _speech_entry(self) -> Any:
        """The loaded model that speaks for this session: the one ``x_yunshu_speech_model`` names, else the first."""
        manager = getattr(self.registry, "model_manager", None)
        want = getattr(getattr(self, "session", None), "x_yunshu_speech_model", None)
        entries = [
            e
            for e in (manager.list_entries() if manager is not None else ())
            if e.is_loaded and hasattr(e.engine, "synthesize")
        ]
        named = [e for e in entries if getattr(e, "model_id", None) == want]
        return next(iter(named or entries), None)

    def _speech_voices(self) -> list[str]:
        engine = getattr(self._speech_entry(), "engine", None)
        listed = getattr(engine, "list_voices", None)
        return list(listed()) if callable(listed) else []

    def _model_facts(self) -> dict[str, Any]:
        """What the session says about its models: whether the one that answers hears the call itself and can talk
        full duplex (the model card's words), which model speaks and with which voices."""
        manager = getattr(self.registry, "model_manager", None)
        engine = next(
            (
                e.engine
                for e in (manager.list_entries() if manager is not None else ())
                if e.is_loaded and getattr(e, "model_id", None) == self.session.model
            ),
            None,
        ) or getattr(self, "_initial_engine", None)
        if engine is None:
            get = getattr(self.registry, "get_engine", None)
            engine = get() if callable(get) else None
        config = getattr(engine, "_config", None)
        duplex = False
        if isinstance(config, dict):
            has = senses.of(config)
            duplex = has.full_duplex and has.served_full_duplex
        facts: dict[str, Any] = {
            "x_yunshu_model": {
                "hears_directly": response_omni._omni_realtime_active(self.registry)
                or heard_audio.audio_mode(engine) is not None,
                "full_duplex": duplex,
            }
        }
        if (speaker := self._speech_entry()) is not None:
            facts["x_yunshu_speech_model"] = getattr(speaker, "model_id", None)
            facts["x_yunshu_voices"] = self._speech_voices()
        return facts

    async def _choose_speech_model(self, data: dict) -> dict:
        """``data`` of a session.update with its speech model loaded and set first, so that its voices are known
        when the update's ``voice`` is checked. A model that cannot speak is refused."""
        name = data.get("x_yunshu_speech_model")
        manager = getattr(self.registry, "model_manager", None)
        if not isinstance(name, str) or not name:
            return data
        rest = {k: v for k, v in data.items() if k != "x_yunshu_speech_model"}
        entry = None
        if manager is not None:
            resolve = getattr(manager, "resolve_model_id", None)
            name = (resolve(name) if callable(resolve) else None) or name
            entry = manager.get_entry(name)
        why = None
        if manager is None or entry is None or self._kind_of(name) != "TTS":
            why = f"'{name}' is not a speech model of this server"
        elif not entry.is_loaded:
            try:
                await manager.get_engine(name)
            except Exception as exc:  # noqa: BLE001 - said to the client
                logger.warning("speech model %s did not load", name, exc_info=True)
                why = f"Speech model '{name}' failed to load ({type(exc).__name__})"
        if why:
            await self._client_error(
                why, code="model_not_found", param="session.x_yunshu_speech_model"
            )
            return rest
        self.session.x_yunshu_speech_model = name
        return rest

    def _transcriber_entry(self) -> Any:
        """The loaded model that transcribes for this session: the one ``input_audio_transcription.model`` names, else the
        first."""
        manager = getattr(self.registry, "model_manager", None)
        want = (self.session.input_audio_transcription or {}).get("model")
        resolve = getattr(manager, "resolve_model_id", None)
        if want and callable(resolve):
            want = resolve(want) or want
        entries = [
            e
            for e in (manager.list_entries() if manager is not None else ())
            if e.is_loaded and hasattr(e.engine, "transcribe")
        ]
        named = [e for e in entries if getattr(e, "model_id", None) == want]
        return next(iter(named or entries), None)

    async def _models_notice(self, state: str, text: str) -> None:
        """Tell the client what happens to the session's models (``x_yunshu_models``: released, loading, ready)."""
        await self.send_event(
            events._event(
                RealtimeEvent.SESSION_UPDATED,
                session=self.session.to_dict(),
                x_yunshu_notice=text,
                x_yunshu_models=state,
            )
        )

    async def _leave_models_when_idle(self) -> None:
        """``MODELS_IDLE_S`` after the last reply or transcript the session's models may go; it goes on with ``_hold_models``.
        A microphone that is open says nothing: a forgotten tab has one."""
        manager = getattr(self.registry, "model_manager", None)
        if manager is None or not hasattr(manager, "hold_only"):
            return
        self._used_at = time.monotonic()
        while True:
            await asyncio.sleep(
                max(0.01, self._used_at + MODELS_IDLE_S - time.monotonic())
            )
            if self._active_response is not None and not self._active_response.done():
                self._used_at = time.monotonic()
            idle = time.monotonic() - self._used_at >= MODELS_IDLE_S
            if idle and not self._models_left and self._models_held:
                self._models_left = self._models_held
                await self._models_notice(
                    "released",
                    "This session was not used for a while: its models may be unloaded for others. They are loaded again when "
                    "it goes on.",
                )
            if idle:
                manager.hold_only([])  # a transcriber that heard nothing since, too
                self._used_at = time.monotonic()

    async def _load_again(self, names: list[str]) -> None:
        """The session goes on: its models are loaded if they have been unloaded meanwhile, and held again."""
        manager = self.registry.model_manager
        if manager is None:
            return
        entries = [manager.get_entry(n) for n in names]
        gone = [e.model_id for e in entries if e is not None and not e.is_loaded]
        if gone:
            await self._models_notice("loading", f"Loading {', '.join(gone)} again")
        for name in names:
            try:
                await manager.get_engine(name)  # held by the session's scope
            except Exception as exc:  # noqa: BLE001 - the reply says what it cannot do without it
                logger.warning("a model of an idle session did not come back: %s", exc)
                why = f": {exc}" if isinstance(exc, MemoryError) else ""
                await self._client_error(
                    f"Model '{name}' could not be loaded again{why}",
                    kind="server_error",
                    code="session_model_unavailable",
                )
        if gone:
            await self._models_notice("ready", "The models of this session are loaded")

    async def _hold_models(self, *, goes_on: bool = False) -> None:
        """The session holds the models it uses while it is used (``_leave_models_when_idle``) or changes them: between two
        turns they are idle, and any request that lacks memory could unload them. A reply that runs keeps the one it began
        with; the next one asks again. ``goes_on``: a reply begins. Says at once if they do not leave room for a reply."""
        manager = getattr(self.registry, "model_manager", None)
        if manager is None or not hasattr(manager, "hold_only"):
            return
        if self._active_response is not None and not self._active_response.done():
            return
        if goes_on:
            self._used_at = time.monotonic()
        if self._models_left:
            if not goes_on:
                return
            names, self._models_left = self._models_left, ()
            await self._load_again(names)
        answers = self._secret_kind != "transcription"
        chat = self._resolve_engine() if answers else None
        mine = [
            e
            for e in manager.list_entries()
            if chat is not None and e.engine is chat and e.is_loaded
        ]
        native_duplex = self.session.__dict__.get("duplex", False)
        audio = answers and "audio" in self.session.modalities and not native_duplex
        if not native_duplex and (
            audio or self.session.input_audio_transcription or not mine
        ):
            mine.append(self._transcriber_entry())
        if audio:
            mine.append(self._speech_entry())
        mine = [e for e in mine if e is not None]
        manager.hold_only(mine)
        names = sorted(e.model_id for e in mine)
        self._models_held = names
        short = manager.session_shortfall() if chat is not None else 0
        told = self.__dict__.get("_told_short")
        self._told_short = names if short > 0 else None
        if short > 0 and told != names:
            await self._client_error(
                f"The models of this session ({', '.join(names)}) leave no memory for a reply: {short / 2**30:.1f} GiB more "
                "must be free. Choose smaller models, or raise the memory limit of the server.",
                kind="server_error",
                code="session_models_do_not_fit",
            )

    async def run(self) -> None:
        """Main event loop for the WebSocket session."""
        talks = self._secret_kind != "transcription"
        RealtimeSession.live_talks += talks
        try:
            await self._run()
        finally:
            RealtimeSession.live_talks -= talks

    async def _run(self) -> None:
        duplex.configure(self)
        # Send session.created
        await self.send_event(
            events._event(
                RealtimeEvent.SESSION_CREATED,
                session=self.session.to_dict(),
            )
        )

        # Send conversation.created
        await self.send_event(
            events._event(
                RealtimeEvent.CONVERSATION_CREATED,
                conversation={"id": self.conversation.conversation_id, "items": []},
            )
        )

        # Warn if no engine is available — prevents silent failures on response.create
        # (a transcription session needs none: it loads the transcriber it names)
        if self._secret_kind != "transcription" and self._resolve_engine() is None:
            await self.send_event(
                events._event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": "No inference engine is loaded. Requests will fail until a model is loaded.",
                        "type": "server_error",
                    },
                )
            )

        await self._hold_models()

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
        idle_models = asyncio.create_task(self._leave_models_when_idle())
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
            idle_models.cancel()
            if live := self.__dict__.get("_duplex"):
                await live.close()
            self._cancel_idle_timer()
            if self._draining is not None:
                self._draining[1].cancel()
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
            if semantic := self.__dict__.get("_semantic"):
                semantic.close()
            if kept := self.__dict__.get("_kept_voice"):
                kept.close()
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
            events._event(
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
        if wants_transcription and self.session.__dict__.get("duplex"):
            await self._client_error(
                "A duplex session cannot become a transcription session; reconnect",
                code="session_type_immutable",
            )
            return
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
        if await duplex.handle(self, event):
            return
        if self.dialect == "ga":
            event = wire_ga.from_ga(event)
        event_type = event.get("type", "")
        if wants_transcription and event_type == "session.update":
            await self._dispatch(
                RealtimeSession._handle_transcription_type_update, event, event_type
            )
            return
        handler = _EVENT_HANDLERS.get(event_type)
        if handler is None:
            await self.send_event(
                events._event(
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
                events._event(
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
        if isinstance(session_data, dict) and session_data.get("type") in (
            "realtime",
            "transcription",
        ):
            session_data = {k: v for k, v in session_data.items() if k != "type"}
        if isinstance(session_data, dict):
            session_data = await self._choose_speech_model(session_data)
        previous = self.session.voice
        self.session.update(session_data)
        if self.session.voice != previous and voices.is_saved(self.session.voice):
            problem = self._saved_voice_problem(self.session.voice)
            if problem:
                self.session.voice = previous
                self.session.last_errors.append(("voice", problem))
        voice_unavailable = (
            "audio" in self.session.modalities and not self._voice_available()
        )
        if voice_unavailable:
            self.session.modalities = ["text"]
        self._leave_turn_model()
        notices = [await self._start_asr_load(updated_type)]
        if voice_unavailable:
            notices.append("Audio output unavailable: no speech model is loaded.")
        notice = " ".join(n for n in notices if n)
        await self._hold_models()
        for field, reason in self.session.last_errors:
            await self._client_error(
                f"Invalid session.{field}: {reason}",
                code="invalid_value",
                param=f"session.{field}",
            )
        await self.send_event(
            events._event(
                updated_type,
                session=self.session.to_dict(),
                **({"x_yunshu_notice": notice} if notice else {}),
            )
        )
        return not self.session.last_errors

    def _leave_turn_model(self) -> None:
        """A session that no longer asks for semantic_vad gives its place on the turn model back."""
        turn = self.__dict__.get("_semantic")
        detection = self.session.turn_detection or {}
        if turn is not None and detection.get("type") != "semantic_vad":
            turn.reset()
            turn.close()
            self._semantic = None

    async def _energy_vad_notice(self, limit: int) -> None:
        await self.send_event(
            events._event(
                RealtimeEvent.SESSION_UPDATED,
                session=self.session.to_dict(),
                x_yunshu_notice=(
                    f"semantic_vad runs on the energy VAD for now: all {limit} places on the turn model "
                    "are in use (YUNSHU_REALTIME_TURN_SESSIONS); barge-in, backchannels and held drafts "
                    "are missing until one is free."
                ),
            )
        )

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
                events._event(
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
        if _csize > session_config._max_input_audio_bytes():
            await self.send_event(
                events._event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": "Item content exceeds the maximum allowed size",
                        "type": "invalid_request_error",
                    },
                )
            )
            return
        sent = heard_audio.client_audio_bytes(_content)
        if sent and heard_audio.held_bytes(self.conversation.items) + sent > (
            self._audio_history_budget()
        ):
            await self._client_error(
                "The conversation's audio history is full: delete audio items or send this turn "
                "through input_audio_buffer",
                code="audio_history_full",
                param="item.content",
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
        if self._semantic is not None:
            self._semantic.keep(item.item_id)
        await self.send_event(
            events._event(
                "conversation.item.created",
                previous_item_id=_prev_id,
                item=item.to_dict(),
            )
        )

    async def _send_delta(self, item_id: str, delta: str) -> None:
        await self.send_event(
            events._event(
                "conversation.item.input_audio_transcription.delta",
                item_id=item_id,
                content_index=0,
                delta=delta,
            )
        )

    async def _transcribe_with_deltas(
        self, item_id: str, call, wav_seconds: float, first=None
    ) -> str:
        """``call(on_text)`` (or ``call()`` for a transcriber without ``on_text``) with every piece it decodes sent
        as a ``.delta`` at once; then the rest and ``.completed``. ``first`` runs before the first delta (to announce
        the item). Returns the transcript ("" sends nothing). A turn that was transcribed while it was spoken
        (``_feed_live``) only has to finish."""
        live = self.__dict__.get("_live_turns", {}).pop(item_id, None)
        if live is not None:
            text: str = await live.finish()
            if text is None:  # make it from the whole audio; .completed carries it
                text = await call(None)
                text = (
                    text.get("text", "") if isinstance(text, dict) else str(text or "")
                )
            if text:
                if first is not None:
                    await first()
                await self._finish_transcription(item_id, text, live.sent, wav_seconds)
            return text
        loop = asyncio.get_running_loop()
        pieces: asyncio.Queue[str] = asyncio.Queue()
        task = asyncio.ensure_future(
            call(lambda p: loop.call_soon_threadsafe(pieces.put_nowait, p))
        )
        sent = ""
        getter = None
        try:
            while not (task.done() and pieces.empty()):
                getter = asyncio.ensure_future(pieces.get())
                await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
                if not getter.done():
                    getter.cancel()
                    continue
                piece = getter.result() if sent else getter.result().lstrip()
                if not piece:
                    continue
                if not sent and first is not None:
                    await first()
                await self._send_delta(item_id, piece)
                sent += piece
        finally:
            if getter is not None and not getter.done():
                getter.cancel()
            if not task.done():
                task.cancel()
            # The caller owns the WAV: finish recognition cleanup before it can unlink it.
            with contextlib.suppress(asyncio.CancelledError):
                await task
        out = await task
        text = out.get("text", "") if isinstance(out, dict) else str(out or "")
        if not text:
            return ""
        if not sent and first is not None:
            await first()
        await self._finish_transcription(item_id, text, sent, wav_seconds)
        return text

    async def _finish_transcription(
        self, item_id: str, text: str, sent: str, seconds: float
    ) -> None:
        """The text no delta carried, then ``.completed`` (the authoritative transcript) with its usage."""
        if self._key_id:
            from ..security import key_store
            from ..x_yunshu import approx_tokens

            key_store.get_store().account(self._key_id, completion=approx_tokens(text))
        said = sent.rstrip()
        if not said:
            await self._send_delta(item_id, text)
        elif text.lstrip().startswith(said) and text.lstrip()[len(said) :]:
            await self._send_delta(item_id, text.lstrip()[len(said) :])
        await self.send_event(
            events._event(
                RealtimeEvent.CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_COMPLETED,
                item_id=item_id,
                content_index=0,
                transcript=text,
                usage={"type": "duration", "seconds": round(seconds, 2)},
            )
        )

    def _live_transcriber(self):
        """The session's transcriber when it decodes while the person speaks, else None."""
        tr = getattr(self.session, "input_audio_transcription", None)
        # never another model in the named one's place
        if tr is None or self._asr_load() is not None:
            return None
        entry = self._transcriber_entry()
        asr = None if entry is None else entry.engine
        return asr if getattr(asr, "can_stream_live", False) else None

    def _asr_named(self) -> tuple[str, Any]:
        """The transcription model the session names, and its registry entry (None: no such transcriber)."""
        tr = getattr(self.session, "input_audio_transcription", None)
        name = str(tr.get("model") or "") if isinstance(tr, dict) else ""
        manager = getattr(self.registry, "model_manager", None)
        if not name or manager is None:
            return name, None
        resolve = getattr(manager, "resolve_model_id", None)
        found = resolve(name) if callable(resolve) else name
        entry_of = getattr(manager, "get_entry", None)
        entry = entry_of(found) if found and callable(entry_of) else None
        if entry is not None and entry.model_type is not ModelType.ASR:
            entry = None
        return name, entry

    def _asr_load(self, *, retry: bool = False) -> asyncio.Task | None:
        """The load of the transcriber the session names: a registered model that a request names is loaded on
        demand, through the load every route uses. None when there is nothing to load."""
        entry = self._asr_named()[1]
        if entry is None or entry.is_loaded:
            return None
        have = self.__dict__.get("_asr_loading")
        if have is not None and have[0] == entry.model_id:
            running: asyncio.Task = have[1]
            failed = running.done() and (
                running.cancelled() or running.exception() is not None
            )
            if not running.done() or (failed and not retry):
                return running
        task = asyncio.create_task(self.registry.get_engine_for_model(entry.model_id))
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
        self._asr_loading = (entry.model_id, task)
        return task

    async def _asr_ready(self) -> dict | None:
        """Wait for the named transcriber, and hold it. The error to report when it could not be loaded."""
        task = self._asr_load(retry=True)
        if task is None:
            return None
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - reported to the client
            return self._asr_load_error(e)
        await self._hold_models()
        return None

    def _asr_load_error(self, exc: Exception) -> dict:
        name = self._asr_named()[0]
        logger.warning("transcription model %s could not be loaded: %s", name, exc)
        if isinstance(exc, (MemoryError, EngineMemoryError, MemoryBusyError)):
            return {
                "type": "server_error",
                "code": "insufficient_memory",
                "message": f"Not enough memory to load '{name}': {exc}",
                "param": "session.input_audio_transcription.model",
            }
        return {
            "type": "server_error",
            "code": "model_load_failed",
            "message": f"Model '{name}' failed to load; see the server log",
            "param": "session.input_audio_transcription.model",
        }

    async def _start_asr_load(self, updated_type: str) -> str | None:
        """At session.update: load the named transcriber while the audio keeps arriving. Returns the notice for
        session.updated."""
        name, entry = self._asr_named()
        manager = getattr(self.registry, "model_manager", None)
        if not name or manager is None:
            return None
        if entry is None:
            if self._transcriber_entry() is None:
                await self._client_error(
                    f"Transcription model '{name}' not found",
                    code="model_not_found",
                    param="session.input_audio_transcription.model",
                )
            return None
        task = self._asr_load(retry=True)
        if task is None:
            return None
        if self.__dict__.get("_asr_told") is not task:
            self._asr_told = task
            watch = asyncio.create_task(self._after_asr_load(task, updated_type))
            tasks = self.__dict__.setdefault("_lane_tasks", set())
            tasks.add(watch)
            watch.add_done_callback(tasks.discard)
        return f"Loading transcription model {entry.model_id}; audio sent meanwhile is kept."

    async def _after_asr_load(self, task: asyncio.Task, updated_type: str) -> None:
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - reported to the client
            await self.send_event(
                events._event(RealtimeEvent.ERROR, error=self._asr_load_error(e))
            )
            return
        await self._hold_models()
        await self.send_event(
            events._event(
                updated_type,
                session=self.session.to_dict(),
                x_yunshu_notice=f"Transcription model {self._asr_named()[0]} is loaded.",
            )
        )
        await self._feed_live()  # a turn spoken during the load is caught up

    async def _feed_live(self) -> None:
        """Give the turn being spoken to a transcriber that takes audio as it arrives. With server VAD a turn starts
        at speech_started (with its pre-roll); without it, at the first audio of the buffer."""
        turns = self.__dict__.setdefault("_live_turns", {})
        current = self._pending_user_item_id
        for item_id, turn in list(turns.items()):  # a turn that will not be committed
            if item_id != current and not turn.audio.closed:
                turns.pop(item_id).cancel()
        turn_detection = self.session.turn_detection
        vad = semantic_turn.is_vad_type(turn_detection)
        if not self._audio_buffer or (vad and not self._vad_speaking):
            return
        turn = turns.get(current) if current else None
        if turn is None:
            asr = self._live_transcriber()
            if asr is None or not await self._check_key():
                return
            if current is None:
                current = self._pending_user_item_id = f"item_{uuid.uuid4().hex[:8]}"
            rate = (
                8000
                if "g711" in str(self.session.input_audio_format).lower()
                else 24000
            )
            start = self._audio_origin
            if vad:
                pad = int(turn_detection.get("prefix_padding_ms", 300))
                start += max(
                    0,
                    getattr(self, "_vad_speech_start_offset", 0)
                    - int(pad / 1000 * rate) * 2,
                )
            turn = turns[current] = LiveTurn(
                asr, rate, start, functools.partial(self._send_delta, current)
            )
            tasks = self.__dict__.setdefault("_lane_tasks", set())
            tasks.add(turn.task)
            turn.task.add_done_callback(tasks.discard)
        turn.feed(self._audio_buffer, self._audio_origin)

    def _end_live(self, item_id: str) -> None:
        """The commit takes the buffer now: the turn being spoken gets its last audio and is over."""
        turn = self.__dict__.get("_live_turns", {}).get(item_id)
        if turn is not None:
            turn.feed(self._audio_buffer, self._audio_origin)
            turn.audio.close()

    async def _transcription_failed(self, item_id: str, error: dict) -> None:
        await self.send_event(
            events._event(
                "conversation.item.input_audio_transcription.failed",
                item_id=item_id,
                content_index=0,
                error=error,
            )
        )

    async def _send_transcription(self, item_id: str, text: str) -> None:
        """A transcription that arrived in one piece."""
        await self._finish_transcription(item_id, text, "", 0.0)

    async def _handle_conversation_item_retrieve(self, event: dict) -> None:
        """conversation.item.retrieve: the stored item as ``conversation.item.retrieved``."""
        item_id = event.get("item_id")
        if not isinstance(item_id, str) or not item_id:
            await self._client_error("Missing item_id", param="item_id")
            return
        item = self.conversation.get_item(item_id)
        if item is None:
            await self._client_error(
                f"Item {item_id} not found", code="item_not_found", param="item_id"
            )
            return
        await self.send_event(
            events._event("conversation.item.retrieved", item=item.to_dict())
        )

    async def _handle_conversation_item_delete(self, event: dict) -> None:
        """Handle conversation.item.delete — remove an item from conversation.

        Removes the item with the specified item_id from the conversation.
        Sends conversation.item.deleted confirmation event.
        """
        item_id = event.get("item_id", "")
        if not item_id:
            await self.send_event(
                events._event(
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
                events._event(
                    "conversation.item.deleted",
                    item_id=item_id,
                )
            )
        else:
            await self.send_event(
                events._event(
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
                events._event(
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
                events._event(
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
                    _spoken = self.__dict__.get("_spoken_pieces", {}).get(item_id)
                    if (
                        _spoken
                        and _tr
                        and isinstance(_dur, (int, float))
                        and audio_end_ms < _dur
                    ):
                        c["transcript"] = heard(_spoken, audio_end_ms)
                    elif (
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
            events._event(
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
                events._event(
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
                events._event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": "Response already in progress",
                        "type": "server_error",
                    },
                )
            )
            return

        await self._hold_models(goes_on=True)

        response_config = event.get("response", {})
        if "input" in response_config and not isinstance(
            response_config["input"], list
        ):
            await self.send_event(
                events._event(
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
        voice_unavailable = "audio" in modalities and not self._voice_available()
        if voice_unavailable:
            modalities = ["text"]

        # before the try: the failure path settles the slot with this response's usage (none yet),
        # not the previous response's, which was already accounted
        self._last_usage = (0, 0)
        try:
            await self.send_event(
                events._event(
                    RealtimeEvent.RESPONSE_CREATED,
                    response={
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "in_progress",
                        "modalities": modalities,
                    },
                    **(
                        {
                            "x_yunshu_notice": "Audio output unavailable: no speech model is loaded."
                        }
                        if voice_unavailable
                        else {}
                    ),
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
        cast(Any, self._active_response)._response_id = response_id
        cast(Any, self._active_response)._item_id = item_id
        self._active_modalities = modalities

    def _parse_tool_calls(
        self, text: str, tools, *, engine, cut: bool = False, lost: list | None = None
    ) -> tuple[list, str]:
        """Tool calls in the generating model's formats (objects with ``name`` /
        ``arguments``) and the text without their markup."""
        from types import SimpleNamespace

        from yunshu_engine.tool_format import parse_tool_output, tool_formats

        calls, visible = parse_tool_output(
            text, tool_formats(engine), tools, cut=cut, lost=lost
        )
        return [SimpleNamespace(**c) for c in calls], visible.strip()

    def _extract_visible_and_tool_calls(
        self,
        full_text: str,
        snap_tools: list[dict],
        snap_tool_choice: str | dict,
        snap_model: str | None,
        oob: bool,
        cut: bool = False,
        lost: list | None = None,
        *,
        engine: Any,
    ) -> tuple[list[ConversationItem], str]:
        """Strip reasoning/tool markup from a completed generation and build the
        function_call items for any tool calls it contains. Returns
        ``(fc_items, visible_text)``.

        Shared by the cascade (``_generate_response``) and the native-omni
        (``_generate_response_omni``) paths so both emit tool calls identically.
        The caller stores the reply's message item and then these (``_store_calls``).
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
                _, visible_text = extract_thinking(
                    full_text, self._reasoning_model(snap_model, engine)
                )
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
            calls, visible_text = self._parse_tool_calls(
                visible_text, snap_tools, engine=engine, cut=cut, lost=lost
            )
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
                fc_items.append(fc_item)
        return fc_items, visible_text

    def _store_calls(self, fc_items: list[ConversationItem], oob: bool) -> None:
        """Into history after the reply's own message, as the model wrote them. Out-of-band
        (conversation="none") calls reach the client but are not stored."""
        if not oob:
            for item in fc_items:
                self.conversation.add_item(item)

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
                events._event(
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
                events._event(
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
                events._event(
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
                events._event(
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
        # response_omni._omni_realtime_active(self.registry) is False → fall through to the cascade below.
        if response_omni._omni_realtime_active(self.registry):
            await self._generate_response_omni(response_id, item_id, modalities, config)
            return
        # Create cancel_event so engine can check for cancellation
        self._cancel_event = _ResponseCancel()
        # (self-audit R2): fresh response → no terminal response.done yet.
        self._response_done_emitted = False
        self._partial_text = ""
        self._response_outputs = {}
        self._response_pipeline = None
        speech: asyncio.Task | None = None  # the voice, while the text still comes
        try:
            # honor per-response config overrides (instructions/voice/
            # tools) from response.create — previously only session-level values
            # were used, so a turn-specific instruction/voice/tool set was ignored.
            _instr_override = config.get("instructions")
            messages = self._build_messages(
                instructions_override=_instr_override,
                input_items=config.get("input"),
                audio=self._hears(self._resolve_engine()),
                images=bool(getattr(self._resolve_engine(), "has_vision", False)),
            )
            if not messages:
                await self.send_event(
                    events._event(
                        RealtimeEvent.ERROR,
                        error={
                            "message": "No messages in conversation",
                            "type": "server_error",
                        },
                    )
                )
                await self._fail_response(
                    response_id,
                    item_id,
                    "No messages in conversation",
                    "empty_conversation",
                )
                return

            engine = self._resp_engine = self._resolve_engine()
            if engine is None:
                await self.send_event(
                    events._event(
                        RealtimeEvent.ERROR,
                        error={
                            "message": "No engine available",
                            "type": "server_error",
                        },
                    )
                )
                await self._fail_response(
                    response_id, item_id, "No engine available", "engine_unavailable"
                )
                return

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
                        "tools": response_text._chat_tools(_snap_tools),
                        "tool_choice": response_text._chat_tool_choice(
                            _snap_tool_choice
                        ),
                    }
                else:
                    messages = response_omni._with_tools_system(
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
            _snap_voice = cast(
                str, voices.voice_id(config.get("voice") or self.session.voice)
            )
            # per-response output_audio_format override (a documented OpenAI Realtime
            # per-response field), snapshotted like voice. _encode_output_audio used to read
            # self.session.output_audio_format LIVE, so a per-response override (e.g. session
            # pcm16 + response.create output_audio_format=g711_ulaw) was silently dropped and
            # the audio was encoded at the wrong format/rate (the class). An invalid value
            # falls back to the session format (mirrors SessionConfig.update validation).
            _snap_out_fmt = config.get("output_audio_format")
            if _snap_out_fmt not in self.session.SUPPORTED_AUDIO_FORMATS:
                _snap_out_fmt = self.session.output_audio_format
            self._resp_fmt = _snap_out_fmt

            # sampling is read from the live session here, BEFORE the send_event awaits below: a
            # session.update landing during them must not change this in-flight response.
            from ..sampling_defaults import model_path_for

            creq = realtime_parser.parse(
                self.session,
                config,
                model_path=model_path_for(self.registry, _snap_model),
                tool_kwargs=_native_tools,
            )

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
                events._event(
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
                events._event(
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

            assert (
                creq.max_tokens is not None
            )  # Realtime parser always resolves a finite cap.
            messages = self._fit_to_window(messages, creq.max_tokens, engine)
            stream = engine.generate_stream(
                prompt=messages,
                **to_engine_kwargs(creq, cancel_event=self._engine_cancel()),
            )
            pipeline = self._response_pipeline = OutputEvents(stream)
            # tool-call markup never reaches the text deltas (as on chat / responses): the streamer holds it,
            # the post-generation extraction below still builds the function_call items from the raw text
            _tool_streamer = None
            if _snap_tools:
                from yunshu_engine.tool_call_streamer import ToolCallStreamer
                from yunshu_engine.tool_format import tool_formats

                _tool_streamer = ToolCallStreamer(
                    tool_formats(engine), tools=_snap_tools
                )
            _lost_calls: list = []
            _streamed_text = ""
            feed = (
                SentenceFeed(thinking=bool(creq.enable_thinking))
                if "audio" in modalities
                else None
            )

            async def _send_text_delta(delta: str) -> None:
                nonlocal _streamed_text, speech
                if not delta:
                    return
                _streamed_text += delta
                self._partial_text = _streamed_text
                if "text" in modalities:
                    await self.send_event(
                        events._event(
                            RealtimeEvent.RESPONSE_TEXT_DELTA,
                            response_id=response_id,
                            item_id=item_id,
                            output_index=0,
                            content_index=0,
                            delta=delta,
                        )
                    )
                # stream the transcript for audio responses.
                if "audio" in modalities:
                    await self.send_event(
                        events._event(
                            RealtimeEvent.RESPONSE_AUDIO_TRANSCRIPT_DELTA,
                            response_id=response_id,
                            item_id=item_id,
                            output_index=0,
                            content_index=0,
                            delta=delta,
                        )
                    )
                # the first complete sentence goes to the voice; the rest follows it
                if feed is not None:
                    feed.push(delta)
                    if feed.started and speech is None:
                        speech = asyncio.create_task(
                            self._synthesize_audio_response(
                                feed,
                                response_id,
                                item_id,
                                voice=_snap_voice,
                                out_fmt=_snap_out_fmt,
                            )
                        )

            try:
                async for ev in pipeline:
                    if ev.kind == "reasoning" and feed is not None:
                        feed.reasoning_apart()
                    if ev.kind != "text" or not ev.text:
                        continue
                    if _tool_streamer is None:
                        await _send_text_delta(ev.text)
                    else:
                        for out in _tool_streamer.process_token(ev.text):
                            await _send_text_delta(out.text)
                if _tool_streamer is not None:
                    for out in _tool_streamer.flush(
                        cut=output_was_cut(
                            pipeline.state.finish_reason, pipeline.state.matched_stop
                        )
                    ):
                        await _send_text_delta(out.text)
                    if (
                        _tool_streamer.not_delivered
                        and not _tool_streamer.delivered_call
                        and (_tool_streamer.lost_call or not _streamed_text.strip())
                        and not pipeline.state.matched_stop
                    ):
                        _lost_calls.append("call")
            finally:
                await pipeline.aclose()
            # the raw text feeds the post-generation extraction; the streamed text is what the client saw
            raw_text = pipeline.state.text
            full_text = _streamed_text if _tool_streamer is not None else raw_text
            _usage_pt = pipeline.state.prompt_tokens
            _usage_ct = pipeline.state.completion_tokens

            # text done
            if "text" in modalities:
                await self.send_event(
                    events._event(
                        RealtimeEvent.RESPONSE_TEXT_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                        text=full_text,
                    )
                )
            # Reasoning and tool-call markup leave the visible transcript, and each call becomes a function_call
            # item (persisted unless out-of-band): the one helper the native-omni path uses too.
            _fc_items, _visible_text = self._extract_visible_and_tool_calls(
                raw_text,
                _snap_tools,
                _snap_tool_choice,
                _snap_model,
                _oob,
                cut=output_was_cut(
                    pipeline.state.finish_reason, pipeline.state.matched_stop
                ),
                engine=engine,
            )
            self._partial_text = _visible_text  # what TTS speaks (a cancel keeps it)

            # Audio output: synthesize text to speech if audio modality is requested
            # .
            _calls_sent = False
            if feed is not None:
                feed.close()
            if "audio" in modalities and (_visible_text or speech is not None):
                # Send the calls before the speech ends: the tool need not wait for it, and a
                # barge-in during synthesis would leave a call the client never got.
                # In history before the client has them: it may answer a call at once.
                if _fc_items and not _oob:
                    self.conversation.add_item(
                        self._reply_in_progress(item_id, _visible_text)
                    )
                    self._store_calls(_fc_items, _oob)
                _calls_sent = True
                await self._emit_tool_call_items(response_id, _fc_items)
                if speech is not None:
                    await speech
                else:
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
                    events._event(
                        RealtimeEvent.RESPONSE_AUDIO_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                    )
                )

            # finalize the audio transcript stream for audio responses.
            if "audio" in modalities:
                await self._end_transcript(response_id, item_id, full_text)
            # close the content part (required by the protocol; was missing).
            await self.send_event(
                events._event(
                    "response.content_part.done",
                    response_id=response_id,
                    item_id=item_id,
                    output_index=0,
                    content_index=0,
                    part=self._content_part(full_text),
                )
            )

            # Add assistant item to conversation. when audio was
            # synthesized, store the reply as an AUDIO content part carrying the
            # transcript + a duration_ms estimate. The old text-only part made
            # conversation.item.truncate a silent NO-OP (it only trims audio parts)
            # → after a barge-in the model re-saw the FULL reply. _build_messages
            # already reads the transcript from audio parts, and truncate trims it
            # proportionally to audio_end_ms — so this single change makes barge-in
            # truncation actually work. (duration_ms is the audio sent: _spoken_ms.)
            if "audio" in modalities and _visible_text:
                content_parts = [
                    {
                        "type": "audio",
                        "transcript": _visible_text,
                        "duration_ms": self._spoken_ms(_visible_text, complete=True),
                    }
                ]
            else:
                content_parts = [{"type": "text", "text": _visible_text}]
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
                early = self.conversation.get_item(item_id)
                if early is not None and early.status == "in_progress":
                    early.content, early.status = assistant_item.content, "completed"
                    assistant_item = early
                else:
                    self.conversation.add_item(assistant_item)
                    self._store_calls(_fc_items, _oob)
                await self.send_event(
                    events._event(
                        "conversation.item.created",
                        item=assistant_item.to_dict(),
                    )
                )

            # close the output item before response.done (required by protocol).
            await self.send_event(
                events._event(
                    "response.output_item.done",
                    response_id=response_id,
                    output_index=0,
                    item=assistant_item.to_dict(),
                )
            )
            self._response_item_open = False  # closed on the happy path

            # each function_call is its own output item, after the message item's done (monotonic output order)
            if not _calls_sent:
                await self._emit_tool_call_items(response_id, _fc_items)

            self._last_usage = (_usage_pt, _usage_ct)  # counted to the session key
            # response.done — include usage so metering clients get token counts.
            await self.send_event(
                events._event(
                    RealtimeEvent.RESPONSE_DONE,
                    response={
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "cancelled"
                        if (
                            self._cancel_event is not None
                            and self._cancel_event.is_set()
                        )
                        else "incomplete"
                        if pipeline.state.finish_reason in TRUNCATED_REASONS
                        or _lost_calls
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
            await self._end_failed_speech(speech, modalities, response_id, item_id)
            await self.send_event(
                events._event(
                    RealtimeEvent.ERROR,
                    error={"message": "Out of GPU memory", "type": "memory_error"},
                )
            )
            await self._fail_response(
                response_id, item_id, "Out of GPU memory", "out_of_memory"
            )
        except Exception as e:
            logger.error(f"Realtime generation error: {e}", exc_info=True)
            await self._end_failed_speech(speech, modalities, response_id, item_id)
            _err_message = (
                str(e) if isinstance(e, EngineStreamError) else "Internal server error"
            )
            await self.send_event(
                events._event(
                    RealtimeEvent.ERROR,
                    error={"message": _err_message, "type": "server_error"},
                )
            )
            await self._fail_response(
                response_id, item_id, _err_message, "generation_failed"
            )
        finally:
            if speech is not None and not speech.done():
                speech.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await speech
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
        self._partial_text = ""
        self._response_outputs = {}
        self._response_pipeline = None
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
                from ..routers.omni import _resolve_media

                with contextlib.suppress(Exception):
                    _image_path = await _resolve_media(_img_ref, "image", _img_tmp)
            if _audio_in and _audio_in[0]:
                pcm_bytes, in_rate = _audio_in
                _tmp_audio_path = audio_codec._write_pcm16_wav(pcm_bytes, in_rate)
                _audio_path = _tmp_audio_path
                # persona-only text; the spoken audio is the user's actual turn
                prompt = (
                    response_omni._omni_system_text(_messages)
                    or "Respond to the user's speech."
                )
            else:
                prompt = response_omni._messages_to_omni_prompt(_messages)
            if not prompt:
                await self.send_event(
                    events._event(
                        RealtimeEvent.ERROR,
                        error={
                            "message": "No messages in conversation",
                            "type": "server_error",
                        },
                    )
                )
                await self._fail_response(
                    response_id,
                    item_id,
                    "No messages in conversation",
                    "empty_conversation",
                )
                return

            _snap_voice = config.get("voice") or self.session.voice
            _snap_out_fmt = config.get("output_audio_format")
            if _snap_out_fmt not in self.session.SUPPORTED_AUDIO_FORMATS:
                _snap_out_fmt = self.session.output_audio_format
            self._resp_fmt = _snap_out_fmt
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
            # intact. tool_choice is honored inside response_omni._omni_tools_prompt.
            if _snap_tools:
                _tools_sys = response_omni._omni_tools_prompt(
                    _snap_tools, _snap_tool_choice
                )
                if _tools_sys:
                    prompt = f"{_tools_sys}\n\n{prompt}" if prompt else _tools_sys

            from ..routers.omni import get_omni_engine

            eng = self._resp_engine = get_omni_engine(self.registry)

            # Lifecycle open (flag set BEFORE the awaits so a cancel landing mid-send
            # still balances via _close_response_item — mirrors the cascade's R1 fix).
            self._response_item_open = True
            await self.send_event(
                events._event(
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
                events._event(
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
            _omni_cut = False
            async with contextlib.aclosing(
                eng.stream(
                    prompt,
                    audio_path=_audio_path,
                    image_path=_image_path,
                    speaker=_snap_voice or None,
                )
            ) as turn:
                async for ch in turn:
                    if ch.kind == "done" and isinstance(ch.data, dict):
                        _omni_cut = ch.data.get("finish_reason") == "length"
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
                                events._event(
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
                                events._event(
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
                        pcm = audio_codec._f32_to_pcm16_bytes(
                            ch.data
                        )  # Talker f32 @ eng.sample_rate
                        _omni_sr = getattr(eng, "sample_rate", 24000)
                        out, _csz = self._encode_output_audio(
                            pcm, _omni_sr, fmt=_snap_out_fmt
                        )
                        offset = 0
                        while offset < len(out):
                            sub = out[offset : offset + _csz]
                            await self.send_event(
                                events._event(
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
            _omni_lost: list = []
            if _snap_tools:
                _snap_model = getattr(eng, "model_path", None) or self.session.model
                _fc_items, _visible_text = self._extract_visible_and_tool_calls(
                    full_text,
                    _snap_tools,
                    _snap_tool_choice,
                    _snap_model,
                    _oob,
                    lost=_omni_lost,
                    engine=eng,
                )
            self._partial_text = _visible_text

            if "text" in modalities:
                # the cascade path always closed the text stream; the omni
                # path forgot, so a text-modality client never saw text.done.
                await self.send_event(
                    events._event(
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
                    events._event(
                        RealtimeEvent.RESPONSE_AUDIO_TRANSCRIPT_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                        transcript=_visible_text,
                    )
                )
                await self.send_event(
                    events._event(
                        RealtimeEvent.RESPONSE_AUDIO_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                    )
                )
            await self.send_event(
                events._event(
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
                        "duration_ms": self._spoken_ms(_visible_text, complete=True),
                    }
                ]
            else:
                content_parts = [{"type": "text", "text": _visible_text}]
            assistant_item = ConversationItem(
                item_id=item_id,
                item_type="message",
                role="assistant",
                content=content_parts,
            )
            assistant_item.status = "completed"
            if not _oob:
                self.conversation.add_item(assistant_item)
                self._store_calls(_fc_items, _oob)
                await self.send_event(
                    events._event(
                        "conversation.item.created",
                        item=assistant_item.to_dict(),
                    )
                )
            await self.send_event(
                events._event(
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
            # The omni engine reports no token counts: estimate them, so the reply is
            # counted to the session key.
            from ..x_yunshu import approx_tokens

            self._last_usage = (approx_tokens(prompt), approx_tokens(full_text))
            await self.send_event(
                events._event(
                    RealtimeEvent.RESPONSE_DONE,
                    response={
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "cancelled"
                        if (
                            self._cancel_event is not None
                            and self._cancel_event.is_set()
                        )
                        else "incomplete"
                        if (_omni_lost and not _fc_items) or _omni_cut
                        else "completed",
                        "output": [assistant_item.to_dict()]
                        + [fi.to_dict() for fi in _fc_items],
                        "usage": {
                            "total_tokens": sum(self._last_usage),
                            "input_tokens": self._last_usage[0],
                            "output_tokens": self._last_usage[1],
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
                events._event(
                    RealtimeEvent.ERROR,
                    error={"message": "Internal server error", "type": "server_error"},
                )
            )
            await self._fail_response(
                response_id, item_id, "Internal server error", "generation_failed"
            )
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
                events._event(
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
            # Reply audio the transport still holds (WebRTC paces up to 2 s) goes now, not when the
            # task has unwound: nothing can be appended between the cancel above and this.
            self._drop_queued_audio()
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
                    events._event(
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
            if _had_audio and self._response_item_open:
                await self._end_transcript(response_id, item_id, _kept, locked=True)
            # (self-audit): close the OPEN output item (added but not yet done) so a
            # cancel/barge-in doesn't leave a dangling in-progress item for SDK clients.
            await self._close_response_item(
                response_id, item_id, status="incomplete", text=_kept, locked=True
            )
            await self._locked_send_event(
                events._event(
                    RealtimeEvent.RESPONSE_DONE,
                    response={
                        "id": response_id,
                        "object": "realtime.response",
                        "status": "cancelled",
                    },
                )
            )
            self._response_done_emitted = True  # (self-audit R2)

    def _reply_in_progress(self, item_id: str, text: str) -> ConversationItem:
        """The reply's item while it is still being spoken, ahead of the calls it made."""
        item = ConversationItem(
            item_id=item_id,
            item_type="message",
            role="assistant",
            content=[
                {
                    "type": "audio",
                    "transcript": text,
                    "duration_ms": self._spoken_ms(text, complete=False),
                }
            ],
        )
        item.status = "in_progress"
        return item

    def _reasoning_model(self, model_id: str | None, engine: Any) -> str | None:
        """What the reasoning parser is asked by: the served engine's model path (what its checkpoint declared is kept
        under it, so an alias or ``org/name`` id finds it, and two directories of one name stay apart), else the id."""
        with contextlib.suppress(Exception):
            path = getattr(engine, "_model_path", None)
            if path:
                return str(path)
        return model_id

    async def _keep_interrupted_item(self, item_id: str, had_audio: bool) -> str:
        """Add the interrupted response's partial assistant item (status incomplete) to the
        conversation, as OpenAI keeps it, and return its text ("" when nothing was kept)."""
        if self._partial_oob:
            return ""
        text = self._partial_text or ""
        if "<think" in text:
            from ..streaming import extract_thinking

            with contextlib.suppress(Exception):
                _, text = extract_thinking(
                    text, self._reasoning_model(self.session.model, self._resp_engine)
                )
        early = self.conversation.get_item(item_id)
        if not text or (early is not None and early.status != "in_progress"):
            return text
        if had_audio:
            part = {
                "type": "audio",
                "transcript": text,
                "duration_ms": self._spoken_ms(text, complete=False),
            }
        else:
            part = {"type": "text", "text": text}
        if early is not None:  # stored before the speech, its calls after it
            # a part the client already truncated stays as truncated
            if not any("audio_end_ms" in c for c in early.content):
                early.content = [part]
            item = early
        else:
            item = ConversationItem(
                item_id=item_id, item_type="message", role="assistant", content=[part]
            )
            self.conversation.add_item(item)
        item.status = "incomplete"
        await self._locked_send_event(
            events._event("conversation.item.created", item=item.to_dict())
        )
        return text

    async def _fail_response(
        self, response_id: str, item_id: str, message: str, code: str
    ) -> None:
        """Finish a failed response with the same output item that the client saw close.

        No token count is invented when generation failed before it reported usage.
        """
        output = dict(getattr(self, "_response_outputs", {}))
        pipeline = getattr(self, "_response_pipeline", None)
        usage = None
        if pipeline is not None:
            pt, ct = pipeline.state.prompt_tokens, pipeline.state.completion_tokens
            usage = {"total_tokens": pt + ct, "input_tokens": pt, "output_tokens": ct}
        text = self._partial_text or ""
        if getattr(self, "_response_item_open", False):
            output[0] = {
                "id": item_id,
                "type": "message",
                "role": "assistant",
                "content": [self._content_part(text)],
                "status": "incomplete",
            }
        await self._close_response_item(
            response_id, item_id, status="incomplete", text=text
        )
        await self.send_event(
            events._event(
                RealtimeEvent.RESPONSE_DONE,
                response={
                    "id": response_id,
                    "object": "realtime.response",
                    "status": "failed",
                    "status_details": {
                        "type": "failed",
                        "error": {
                            "type": "server_error",
                            "code": code,
                            "message": message,
                        },
                    },
                    "output": [output[i] for i in sorted(output)],
                    "usage": usage,
                },
            )
        )
        self._response_done_emitted = True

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
            events._event(
                "response.content_part.done",
                response_id=response_id,
                item_id=item_id,
                output_index=0,
                content_index=0,
                part=self._content_part(text),
            )
        )
        await _send(
            events._event(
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

    async def _end_failed_speech(
        self,
        speech: asyncio.Task | None,
        modalities: list[str],
        response_id: str,
        item_id: str,
    ) -> None:
        """A reply whose writing failed: stop its voice, then end its audio and transcript."""
        if speech is not None and not speech.done():
            speech.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await speech
        if "audio" not in modalities or not self._response_item_open:
            return
        if self._audio_done_for != response_id:
            self._audio_done_for = response_id
            await self.send_event(
                events._event(
                    RealtimeEvent.RESPONSE_AUDIO_DONE,
                    response_id=response_id,
                    item_id=item_id,
                    output_index=0,
                    content_index=0,
                )
            )
        await self._end_transcript(response_id, item_id, self._partial_text or "")

    async def _end_transcript(
        self, response_id: str, item_id: str, text: str, locked: bool = False
    ) -> None:
        """transcript.done once per reply, also for one that was interrupted or failed."""
        if self._transcript_done_for == response_id:
            return
        self._transcript_done_for = response_id
        send = self._locked_send_event if locked else self.send_event
        await send(
            events._event(
                RealtimeEvent.RESPONSE_AUDIO_TRANSCRIPT_DONE,
                response_id=response_id,
                item_id=item_id,
                output_index=0,
                content_index=0,
                transcript=text,
            )
        )

    def _engine_cancel(self) -> asyncio.Event | None:
        """The cancel event one engine call of the active response gets (see ``_ResponseCancel``)."""
        ev = self._cancel_event
        return ev.child() if isinstance(ev, _ResponseCancel) else ev

    async def _synthesize_audio_response(
        self,
        text: str | SentenceFeed,
        response_id: str,
        item_id: str,
        voice: str | None = None,
        out_fmt: str | None = None,
    ) -> None:
        """Synthesize text to audio and stream audio deltas as they're produced.

        ``text`` is the whole reply, or the ``SentenceFeed`` of one still being written: each piece is spoken
        as it arrives, in order, without what a voice does not say (``speakable``).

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
                    events._event(
                        RealtimeEvent.RESPONSE_AUDIO_DONE,
                        response_id=response_id,
                        item_id=item_id,
                        output_index=0,
                        content_index=0,
                    )
                )
            except Exception:
                logger.debug("Failed to send audio.done", exc_info=True)

        said_failed = False

        async def _say_failed(reason: str | None = None) -> None:
            """One ``speech_failed`` per reply, without internal text; none for a reply being cancelled."""
            nonlocal said_failed
            if said_failed or (
                self._cancel_event is not None and self._cancel_event.is_set()
            ):
                return
            said_failed = True
            with contextlib.suppress(Exception):
                await self._client_error(
                    reason or "Speech synthesis failed for this reply",
                    kind="server_error",
                    code="speech_failed",
                )

        # what was said, piece by piece: conversation.item.truncate cuts by it
        record: list[list] = []
        by_item = self.__dict__.setdefault("_spoken_pieces", {})
        by_item[item_id] = record
        while len(by_item) > 32:
            del by_item[next(iter(by_item))]
        ms_bytes = 8 if "g711" in str(out_fmt) else 48
        holds = contextlib.ExitStack()  # the voice model counts as in use to the end

        async def _to_say(whole: bool = False) -> AsyncIterator[str]:
            stop = self._cancel_event

            async def _raw() -> AsyncIterator[str]:
                if isinstance(text, str):
                    yield text
                    return
                held = ""
                async for piece in text.pieces():
                    if whole:
                        held += piece
                    else:
                        yield piece
                if held:
                    yield held

            async for piece in _raw():
                if stop is not None and stop.is_set():
                    return
                entry = [piece, 0.0, False]
                record.append(entry)
                if said := speakable(piece):
                    yield said
                entry[2] = True

        try:
            manager = self.registry.model_manager
            if manager is None:
                return

            import base64

            for entry in manager.list_entries():
                if entry.is_loaded and hasattr(entry.engine, "synthesize"):
                    engine = entry.engine
                    if holding := getattr(engine, "holding", None):
                        holds.enter_context(holding())

                    # Prefer streaming synthesis for token-level audio
                    if hasattr(engine, "synthesize_stream"):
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
                        try:
                            name, reference = self._reference_for(engine, voice)
                        except HTTPException as exc:
                            # a saved voice deleted meanwhile, or not this key's: say so and go on speaking
                            await self._voice_unavailable(voice, str(exc.detail))
                            voice = "alloy"
                            name, reference = self._reference_for(engine, voice)
                        _tts_kw: dict = {"voice": name, **reference}
                        # the first reply of a model without voices becomes the session's; while
                        # that reference is short, later replies lengthen it
                        _spoken: list[bytes] | None = (
                            []
                            if voices.SessionVoice.wanted(engine, voice)
                            and self._session_voice().seconds < voices.GOOD_SECONDS
                            else None
                        )
                        if self.session.speed != 1.0:
                            _tts_kw["speed"] = self.session.speed
                        if (
                            self._cancel_event is not None
                            and "cancel_event"
                            in inspect.signature(engine.synthesize_stream).parameters
                        ):
                            _tts_kw["cancel_event"] = self._cancel_event
                        _said = ""
                        failed = False
                        # a model that picks a new speaker each time and cannot be given one says
                        # the reply in one go
                        whole = (
                            getattr(engine, "has_named_voices", True) is False
                            and not reference
                            and _spoken is None
                        )
                        longer: tuple[bytes, str] | None = None  # a longer reference
                        try:
                            async for piece in _to_say(whole):
                                _hdr_stripped = (
                                    False  # each synthesis has its own header
                                )
                                # one reading language for the reply, whatever one sentence looks like
                                _kw = _tts_kw
                                if reader := getattr(engine, "text_language", None):
                                    code = reader(piece, name, None, context=_said)
                                    if isinstance(code, str):
                                        _kw = {**_tts_kw, "lang_code": code}
                                async for chunk in engine.synthesize_stream(
                                    piece, **_kw
                                ):
                                    if chunk.get("error"):
                                        _spoken = None
                                        failed = True
                                        # without this the reply ends with no sound and no reason
                                        # a missing language package says which, as /v1/audio/speech does
                                        await _say_failed(chunk.get("missing_package"))
                                    if chunk.get("is_final"):
                                        continue
                                    audio = chunk.get("audio", b"")
                                    if not audio:
                                        continue
                                    # Strip the WAV header the first chunk carries → raw PCM16.
                                    if not _hdr_stripped:
                                        audio = audio_codec._strip_wav_header(audio)
                                        _hdr_stripped = True
                                    if _spoken is not None:
                                        _spoken.append(audio)
                                    # Convert to the negotiated output format (g711 → 8 kHz μ/A-law).
                                    audio, _csz = self._encode_output_audio(
                                        audio, _in_rate, fmt=out_fmt
                                    )
                                    # Stream in 20ms sub-chunks if the audio chunk is large
                                    record[-1][1] += len(audio) / ms_bytes
                                    offset = 0
                                    while offset < len(audio):
                                        sub = audio[offset : offset + _csz]
                                        chunk_b64 = base64.b64encode(sub).decode()
                                        await self.send_event(
                                            events._event(
                                                RealtimeEvent.RESPONSE_AUDIO_DELTA,
                                                response_id=response_id,
                                                item_id=item_id,
                                                output_index=0,
                                                content_index=0,
                                                delta=chunk_b64,
                                            )
                                        )
                                        offset += _csz
                                _said += piece
                                if (
                                    _spoken is None
                                    or failed
                                    or (
                                        self._cancel_event is not None
                                        and self._cancel_event.is_set()
                                    )
                                ):
                                    pass
                                elif not self._session_voice().path:
                                    # from the first synthesis alone: one speaker, however short
                                    self._session_voice().keep(
                                        b"".join(_spoken), _in_rate, _said, least_s=0.2
                                    )
                                    if self._session_voice().path:
                                        name, reference = self._reference_for(
                                            engine, voice
                                        )
                                        _tts_kw.update(voice=name, **reference)
                                    else:
                                        _spoken = None
                                else:
                                    pcm = b"".join(_spoken)
                                    if len(pcm) <= voices.MAX_SECONDS * 2 * _in_rate:
                                        longer = (
                                            pcm,
                                            _said,
                                        )  # more of the same speaker
                                if failed:
                                    break
                        finally:  # a barge-in keeps what was said to its end
                            kept = self._session_voice()
                            if longer and len(longer[0]) > 2 * _in_rate * kept.seconds:
                                kept.replace(longer[0], _in_rate, longer[1])
                    else:
                        _raw_rate = getattr(engine, "sample_rate", 24000)
                        _in_rate = (
                            int(_raw_rate)
                            if isinstance(_raw_rate, (int, float)) and _raw_rate > 0
                            else 24000
                        )
                        self._pcm16_lin_state = None
                        self._g711_lin_state = None
                        async for piece in _to_say():
                            result = await engine.synthesize(
                                piece,
                                voice=voice,
                                **(
                                    {"speed": self.session.speed}
                                    if self.session.speed != 1.0
                                    else {}
                                ),
                            )
                            # AudioEngine.synthesize returns raw WAV bytes; other
                            # engine variants may return an object/dict carrying it.
                            if isinstance(result, bytes | bytearray):
                                audio_data = result
                            else:
                                audio_data = cast(Any, getattr(result, "audio", None))
                                if audio_data is None and isinstance(result, dict):
                                    audio_data = result.get("audio")
                            if audio_data is None:
                                await _say_failed()
                                break
                            if audio_data is not None:
                                raw_audio = (
                                    audio_data
                                    if isinstance(audio_data, bytes)
                                    else bytes(audio_data)
                                )
                                raw_audio = audio_codec._strip_wav_header(
                                    raw_audio
                                )  # full WAV → raw PCM16
                                raw_audio, _csz = self._encode_output_audio(
                                    raw_audio, _in_rate, fmt=out_fmt
                                )  # → output fmt
                                record[-1][1] += len(raw_audio) / ms_bytes
                                offset = 0
                                while offset < len(raw_audio):
                                    chunk = raw_audio[offset : offset + _csz]
                                    chunk_b64 = base64.b64encode(chunk).decode()
                                    await self.send_event(
                                        events._event(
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
            else:
                async for _ in _to_say():
                    pass  # nothing speaks: the reply is still awaited before audio.done
        except Exception as e:
            logger.error(f"TTS error in realtime session: {e}", exc_info=True)
            # before the first chunk, or an engine without streaming: no error chunk says it
            await _say_failed(str(e) if isinstance(e, ImportError) else None)
            # Always send audio.done on error so the client is not stuck waiting
            # for a terminal audio event that will never arrive.
            await _send_audio_done()
        finally:
            holds.close()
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
            chunk = audio_codec.decode_g711_ulaw(chunk)
        elif fmt == "g711_alaw":
            chunk = audio_codec.decode_g711_alaw(chunk)
        raw_chunk = (
            chunk  # the semantic detector hears the input before noise reduction
        )
        chunk = self._denoise(chunk)

        self._audio_buffer.extend(chunk)

        # cap the buffer. Over the limit → emit a protocol-visible error and
        # discard the buffer + reset VAD state (mirrors input_audio_buffer.clear), rather
        # than letting an un-committing / continuously-speaking client grow RSS unbounded.
        if len(self._audio_buffer) > session_config._max_input_audio_bytes():
            await self.send_event(
                events._event(
                    RealtimeEvent.ERROR,
                    error={
                        "message": (
                            "input_audio_buffer exceeded the maximum size; the buffer was "
                            "cleared. Commit more frequently"
                            + (
                                "."
                                if semantic_turn.is_vad_type(
                                    self.session.turn_detection
                                )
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
            if self._semantic is not None:
                self._semantic.reset()
            return

        # Server-side VAD: energy-based detection, or the semantic detector (ATD) for semantic_vad
        turn_detection = self.session.turn_detection
        if semantic_turn.is_vad_type(turn_detection):
            if turn_detection.get("type") == "semantic_vad":
                if self._semantic is None:
                    self._semantic = semantic_turn.SemanticTurn(self)
                busy = self._vad_speaking or (
                    self._active_response is not None
                    and not self._active_response.done()
                )
                rate = (
                    8000
                    if "g711" in str(self.session.input_audio_format).lower()
                    else 24000
                )
                if self._semantic.sleeps(raw_chunk, rate, busy=busy):
                    pass  # minutes of silence: nothing to detect
                elif await self._semantic.ensure():
                    await self._semantic.feed(raw_chunk)
                else:
                    await self._run_vad(chunk)
            else:
                await self._run_vad(chunk)
            # An always-open mic: while nobody is speaking, idle silence has no
            # use beyond the prefix_padding_ms pre-roll the next utterance keeps, so
            # drop the rest instead of letting it fill the cap (overflow error ~3.5 min).
            if not self._vad_speaking:
                self._trim_idle_audio(turn_detection)
        await self._feed_live()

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
        if turn_detection.get("type") == "semantic_vad":
            _pad_ms = max(
                _pad_ms, semantic_turn.LEAD_MS + 300
            )  # the detector flags a turn chunks late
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
        self._vad_last_speech = False

    def _silero_speech_prob(self, audio_chunk: bytes) -> float | None:
        """Speech probability [0,1] for this PCM16 chunk via Silero, NaN while there isn't yet a
        full 32 ms window to score (the last decision stands), or None when the backend is
        disabled or unavailable (energy decides). Maintains streaming state (resampler + LSTM + leftover) so windows
        are continuous across the arbitrarily-sized append chunks."""
        model = vad._get_silero_vad()
        if model is None:
            return None
        try:
            import numpy as np

            _in_fmt = str(
                getattr(self.session, "input_audio_format", "pcm16") or "pcm16"
            ).lower()
            in_rate = 8000 if "g711" in _in_fmt else 24000
            pcm16_16k = self._resample_pcm16_linear(
                audio_chunk, in_rate, vad.SILERO_VAD_RATE, "_silero_lin_state"
            )
            if not pcm16_16k:
                return math.nan
            samples = np.frombuffer(pcm16_16k, "<i2").astype(np.float32) / 32767.0
            if self._silero_leftover is not None and len(self._silero_leftover):
                samples = np.concatenate([self._silero_leftover, samples])
            cs = model._branch(vad.SILERO_VAD_RATE).config.chunk_size
            max_prob: float | None = None
            i = 0
            while i + cs <= len(samples):
                p, self._silero_state = model.feed(
                    samples[i : i + cs], self._silero_state, vad.SILERO_VAD_RATE
                )
                prob = float(np.array(p).reshape(-1)[0])
                max_prob = prob if max_prob is None else max(max_prob, prob)
                i += cs
            self._silero_leftover = samples[i:]  # carry the unscored remainder
            return math.nan if max_prob is None else max_prob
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
        if vad._silero_vad_enabled():
            # Silero's first call downloads/loads the model and every feed runs MLX evals:
            # both belong on the engine's single MLX thread, not on the event loop.
            _silero_prob = await executor.run_on_mlx(
                self._silero_speech_prob, audio_chunk
            )
        else:
            _silero_prob = self._silero_speech_prob(audio_chunk)
        if _silero_prob is not None:
            if math.isnan(_silero_prob):  # no full window in this chunk
                speech = self._vad_last_speech
            else:
                speech = self._vad_last_speech = _silero_prob >= threshold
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
                    events._event(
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
                await self._cut_playback()
                await self._handle_response_cancel({})
            elif (
                turn_detection.get("interrupt_response", True)
                and self._vad_speech_bytes / _bytes_per_ms >= _barge_in_min_ms
            ):
                await self._cut_playback()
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
                        events._event(
                            RealtimeEvent.INPUT_AUDIO_BUFFER_SPEECH_STOPPED,
                            audio_end_ms=_speech_end // _bytes_per_ms,
                            item_id=self._pending_user_item_id,
                        )
                    )
                    # Auto-commit and trigger response (OpenAI behavior with server_vad);
                    # in the lane so the ASR does not stall the receive loop.
                    # While a reply runs, a real utterance (interrupt_response off) is taken
                    # too and answered next; only a blip stays buffered for the next turn.
                    if (
                        self._active_response is None
                        or self._active_response.done()
                        or self._vad_speech_bytes / _bytes_per_ms
                        >= turn_detection.get("barge_in_min_ms", 120)
                    ):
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
        self._end_live(self._pending_user_item_id or "")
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
                    events._event(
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
            events._event(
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
        if response_omni._omni_realtime_active(self.registry):
            _omni_in_fmt = str(
                getattr(self.session, "input_audio_format", "pcm16") or "pcm16"
            ).lower()
            self._last_user_audio = (
                audio_data,
                8000 if "g711" in _omni_in_fmt else 24000,
            )

        engine = self._resolve_engine()
        if (
            self._secret_kind != "transcription"
            and not response_omni._omni_realtime_active(self.registry)
            and self._hears(engine)
        ):
            if not await self._check_key():
                return False
            await self._hear_committed(audio_data, _user_item_id, _prev_item_id)
            return True

        # A transcription session never creates a response, so each turn is its request
        # against the key's quotas; a voice turn is admitted with its response (if it gets one),
        # so before its transcription the key is only checked.
        metered = self._secret_kind == "transcription" and bool(self._key_id)
        if not await (self._admit_key() if metered else self._check_key()):
            return False
        try:
            return await self._transcribe_committed(
                audio_data, _user_item_id, _prev_item_id
            )
        finally:
            if metered:
                from ..security import key_store

                key_store.get_store().release(self._key_id)

    async def _hear_committed(
        self, pcm: bytes, item_id: str, previous_item_id: str | None
    ) -> None:
        """The committed turn as an audio item the chat model will hear; its transcript, when the session asks
        for one and an ASR model is loaded, follows the reply."""
        fmt = str(getattr(self.session, "input_audio_format", "pcm16")).lower()
        item = ConversationItem(
            item_id=item_id,
            item_type="message",
            role="user",
            content=[{"type": "input_audio", "transcript": None}],
        )
        item.status = "completed"
        item.wav = heard_audio.wav_of(bytes(pcm), 8000 if "g711" in fmt else 24000)
        item.heard = True
        self.conversation.add_item(item)
        self._bound_heard_audio()
        await self.send_event(
            events._event(
                "conversation.item.created",
                previous_item_id=previous_item_id,
                item=item.to_dict(),
            )
        )
        if self.session.input_audio_transcription is not None:
            task = asyncio.create_task(self._transcribe_beside(item, item.wav))
            tasks = self.__dict__.setdefault("_lane_tasks", set())
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    def _audio_history_budget(self) -> int:
        # six full input buffers: about 20 minutes of 24 kHz audio
        return 6 * session_config._max_input_audio_bytes()

    def _bound_heard_audio(self) -> None:
        heard_audio.keep_within(self.conversation.items, self._audio_history_budget())

    async def _transcribe_beside(self, item: ConversationItem, wav: bytes) -> None:
        """The ASR model's transcript of a turn the chat model hears itself. It shares the GPU with the reply,
        so it starts when no reply is being made."""
        import os
        import tempfile

        await asyncio.sleep(0.1)  # a response.create right behind the commit
        live = item.item_id in self.__dict__.get("_live_turns", {})  # already decoded
        while (
            not live
            and self._active_response is not None
            and not self._active_response.done()
        ):
            await asyncio.wait({self._active_response})
        tr = self.session.input_audio_transcription or {}
        problem = await self._asr_ready()
        if problem is not None:
            await self._transcription_failed(item.item_id, problem)
            return
        entry = self._transcriber_entry()
        asr = None if entry is None else entry.engine
        if asr is None or not self.conversation.has_item(item.item_id):
            return
        fd, path = tempfile.mkstemp(suffix=".wav")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(wav)
            kw = {}
            if tr.get("language") and executor.accepts_language(asr.transcribe):
                kw["language"] = tr["language"]
            text = await self._transcribe_with_deltas(
                item.item_id, _asr_call(asr.transcribe, path, kw), _wav_seconds(path)
            )
            if text:
                item.content[0]["transcript"] = text
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - a failed transcript must not end the session
            logger.warning("input transcription failed: %s", e, exc_info=True)
            await self.send_event(
                events._event(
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
            with contextlib.suppress(OSError):
                os.unlink(path)

    async def _transcribe_committed(
        self, audio_data: bytes, _user_item_id: str, _prev_item_id: str | None
    ) -> bool:
        """Transcribe one committed turn; True when it became a conversation item."""
        # Transcribe via ASR engine
        tmp_path = None
        _item_created = False
        # an idle session gave its models free. To hear whether somebody speaks takes the transcriber only
        for name in self._models_left:
            if self._kind_of(name) == "ASR":
                await self._load_again([name])
        try:
            import os
            import tempfile

            # Convert raw PCM to WAV for ASR engine
            import wave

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

            manager = self.registry.model_manager
            asr_found = False
            problem = await self._asr_ready()
            if problem is not None:
                await self._transcription_failed(_user_item_id, problem)
            if manager is not None and problem is None:
                # input_audio_transcription.model picks the loaded ASR model (else the
                # first one); .language goes to engines that take a language hint.
                _tr = self.session.input_audio_transcription or {}
                _want = _tr.get("model")
                _resolve = getattr(manager, "resolve_model_id", None)
                if _want and callable(_resolve):
                    _want = _resolve(_want) or _want
                _entries = sorted(
                    manager.list_entries(),
                    key=lambda e: bool(_want) and getattr(e, "model_id", None) != _want,
                )
                for entry in _entries:
                    if entry.is_loaded and hasattr(entry.engine, "transcribe"):
                        asr_found = True
                        _kw = {}
                        if _tr.get("language") and executor.accepts_language(
                            entry.engine.transcribe
                        ):
                            _kw["language"] = _tr["language"]
                        item = ConversationItem(
                            item_id=_user_item_id,
                            item_type="message",
                            role="user",
                            content=[{"type": "text", "text": ""}],
                        )

                        async def _announce(item=item):
                            nonlocal _item_created
                            self.conversation.add_item(item)
                            _item_created = True
                            await self.send_event(
                                events._event(
                                    "conversation.item.created", item=item.to_dict()
                                )
                            )

                        text = await self._transcribe_with_deltas(
                            _user_item_id,
                            _asr_call(entry.engine.transcribe, tmp_path, _kw),
                            _wav_seconds(tmp_path),
                            first=_announce,
                        )
                        if text:
                            item.content[0]["text"] = text
                        break
            if problem is not None and not response_omni._omni_realtime_active(
                self.registry
            ):
                pass  # already reported
            elif not asr_found and not response_omni._omni_realtime_active(
                self.registry
            ):
                # No transcribe-capable engine loaded — emit an error event so
                # the client knows the audio buffer was committed but cannot be
                # transcribed.
                await self.send_event(
                    events._event(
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
            await self._transcription_failed(
                _user_item_id,
                {
                    "type": "server_error",
                    "code": "transcription_failed",
                    "message": "Audio transcription failed; see the server log",
                },
            )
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
            events._event(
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
            from ..routers.omni import get_omni_engine

            path = audio_codec._write_pcm16_wav(pcm, rate)
            text = await self._transcribe_with_deltas(
                item.item_id,
                _asr_call(get_omni_engine(self.registry).transcribe, path, {}),
                _wav_seconds(path),
            )
            if not text:
                return
            for part in item.content:
                if isinstance(part, dict) and part.get("type") == "input_audio":
                    part["transcript"] = text
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - a failed transcript must not end the session
            logger.warning("omni input transcription failed: %s", e, exc_info=True)
            await self.send_event(
                events._event(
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
        # also the earlier reply still playing while the next one has no sound yet
        await self._cut_playback()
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
            from ..realtime.dsp import NoiseReducer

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
        if self._semantic is not None:
            self._semantic.reset()
        await self._feed_live()  # drops the turn that was being spoken
        await self.send_event(events._event("input_audio_buffer.cleared"))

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
        # A turn taken while a reply runs is committed after it: the reply's item comes first.
        while self._active_response is not None and not self._active_response.done():
            await asyncio.wait({self._active_response})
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
            response_omni._omni_realtime_active(self.registry)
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

    def _fit_to_window(
        self, messages: list[dict], max_output: int, engine
    ) -> list[dict]:
        """``truncation``: once the prompt would not fit the context window, the oldest turns are
        left out of it (the conversation keeps them), down to ``retention_ratio`` of the room."""
        from yunshu_engine.tokens import IMAGE_TOKEN_ESTIMATE, count_message_tokens

        from ..streaming import get_max_context_window

        setting = self.session.truncation
        if setting == "disabled":
            return messages
        window = get_max_context_window(self.session.model, engine)
        if not window:
            return messages
        room = window - min(max_output, window // 4)
        tok = getattr(engine, "_tokenizer", None) or getattr(engine, "tokenizer", None)
        hears = getattr(engine, "audio_tokens", None)

        def clip_tokens(part: dict) -> int:
            seconds = heard_audio.part_seconds(part)
            if not callable(hears) or seconds is None:
                return IMAGE_TOKEN_ESTIMATE
            return int(hears(seconds))

        def count(msgs: list[dict]) -> int:
            return count_message_tokens(msgs, tok, audio_counter=clip_tokens)

        if count(messages) <= room:
            return messages
        if isinstance(setting, dict):
            room = int(room * setting["retention_ratio"])
        head = 1 if messages[0].get("role") == "system" else 0
        # cut only at a user message no tool call is still waiting across (the user may speak
        # while a tool runs); system messages in the dropped part stay
        from ..responses_context import safe_boundaries

        kept = messages
        for start in safe_boundaries([(None, [m]) for m in messages]):
            if start <= head:
                continue
            notes = [m for m in messages[head:start] if m.get("role") == "system"]
            kept = messages[:head] + notes + messages[start:]
            if count(kept) <= room:
                break
        return kept

    def _build_messages(
        self,
        instructions_override: str | None = None,
        input_items: list | None = None,
        audio: str | None = None,
        images: bool = False,
    ) -> list[dict]:
        """Build messages list from conversation items. ``images``: the model sees, so a turn's ``input_image``
        parts go with it. ``audio`` (``heard_audio.audio_mode``): a model that
        hears gets the turns' audio instead of their transcripts.

        ``input_items`` (``response.create.input``) replaces the conversation as this
        response's context; an empty list clears it.

        ``instructions_override`` lets a per-response
        ``response.create`` carry its own ``instructions`` (a documented OpenAI
        Realtime feature, e.g. "answer in one word" for just this turn) instead
        of always using the session-level instructions.
        """
        messages: list[dict[str, Any]] = []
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
        source = list(source)
        hearable = [
            i
            for i in source
            if audio and i.role == "user" and self._item_wav(i) is not None
        ]
        heard = {id(i) for i in (hearable[-1:] if audio == "last" else hearable)}
        for item in source:
            # feed function calls + tool RESULTS back to the model (they were
            # dropped, so tool calling over realtime never saw its results). Map the
            # OpenAI-Realtime item types to chat-template messages.
            if item.item_type == "function_call":
                call = {
                    "id": item.call_id or item.item_id,
                    "type": "function",
                    "function": {
                        "name": item.name or "",
                        "arguments": item.arguments or "{}",
                    },
                }
                prev = messages[-1] if messages else None
                if prev is not None and prev.get("role") == "assistant":
                    prev.setdefault("tool_calls", []).append(call)  # one turn
                else:
                    messages.append(
                        {"role": "assistant", "content": "", "tool_calls": [call]}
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
            seen = _image_parts(item) if images and item.role == "user" else []
            if id(item) in heard:
                parts = [heard_audio.audio_part(cast(bytes, self._item_wav(item)))]
                parts += seen
                typed = [
                    c.get("text", "")
                    for c in item.content
                    if isinstance(c, dict) and c.get("type") in ("text", "input_text")
                ]
                parts += [{"type": "text", "text": t} for t in typed]
                messages.append({"role": item.role, "content": parts})
                continue
            if not text_parts and getattr(item, "heard", False):
                text_parts = [heard_audio.GONE]  # the turn still happened
            if seen:
                parts = [{"type": "text", "text": t} for t in text_parts]
                messages.append({"role": item.role, "content": seen + parts})
                continue
            if text_parts:
                messages.append(
                    {
                        "role": item.role,
                        "content": "\n".join(text_parts),
                    }
                )
        return messages

    def _hears(self, engine) -> str | None:
        """``heard_audio.audio_mode`` of ``engine`` when this session sends it the audio itself, else None."""
        choice = heard_audio.chosen(
            getattr(self.session, "input_audio_mode", None),
            settings.get("YUNSHU_REALTIME_AUDIO_INPUT"),
        )
        return heard_audio.audio_mode(engine) if choice == "direct" else None

    def _item_wav(self, item: ConversationItem) -> bytes | None:
        """The audio a user item carries: a committed turn's, or a client item's base64 ``audio`` part."""
        if item.wav is None and not item.heard:
            for part in item.content:
                if (
                    isinstance(part, dict)
                    and part.get("type") == "input_audio"
                    and isinstance(part.get("audio"), str)
                ):
                    fmt = str(getattr(self.session, "input_audio_format", "pcm16"))
                    try:
                        item.wav = heard_audio.client_wav(part["audio"], fmt)
                    except ValueError:
                        return None
                    del part["audio"]  # held once, under the history limit
                    item.heard = True
                    self._bound_heard_audio()
                    break
        return item.wav

    def _saved_voice_problem(self, identifier: str) -> str | None:
        """Why this session may not speak with the saved voice ``identifier``, else None."""
        from ..files_store import file_access
        from ..routers.voices import get_record

        try:
            with file_access(*self._access):
                get_record(get_record(identifier, "voice_")["_consent"], "cons_")
        except HTTPException as exc:
            return str(exc.detail)
        return None

    async def _voice_unavailable(self, voice: str | None, reason: str) -> None:
        """One error per saved voice the session cannot speak with."""
        told = self.__dict__.setdefault("_voices_told", set())
        if voice not in told:
            told.add(voice)
            await self._client_error(
                f"Voice {voice!r} is unavailable ({reason}); speaking with the default voice",
                code="voice_unavailable",
                param="session.voice",
            )

    def _reference_for(self, engine, voice: str | None) -> tuple[str | None, dict]:
        """``(voice name, reference arguments)`` for one synthesis."""
        if voices.is_saved(voice):
            from ..files_store import file_access
            from ..routers.voices import reference_of

            with file_access(*self._access):
                path, text = reference_of(voice, engine)
            return "alloy", {"ref_audio": path, "ref_text": text}
        if voices.SessionVoice.wanted(engine, voice):
            return voice, self._session_voice().arguments()
        return voice, {}

    def _session_voice(self) -> voices.SessionVoice:
        kept = self.__dict__.get("_kept_voice")
        if kept is None:
            kept = self._kept_voice = voices.SessionVoice()
        return kept

    def _still_loaded(self, engine: Any) -> bool:
        """The engine the session was opened with, held for it from now on; False when it has been unloaded since."""
        manager = self.registry.model_manager
        if manager is None:
            return True
        entries = list(manager.list_entries())
        for entry in entries:
            if entry.engine is engine:
                manager.hold_loaded(entry)
                return True
        # not one of the manager's: the server's own single engine
        return bool(getattr(engine, "is_loaded", True))

    def _resolve_engine(self):
        """Resolve the inference engine for this session."""
        initial_engine = getattr(self, "_initial_engine", None)
        manager = self.registry.model_manager
        if (
            initial_engine is not None
            and self.session.model == self._initial_model
            and self._still_loaded(initial_engine)
        ):
            return initial_engine

        # Try multi-model
        if manager is not None:
            # If session has a specific model set, prefer matching engine
            if self.session.model and self.session.model != "default":
                for entry in manager.list_entries():
                    if entry.is_loaded and entry.engine is not None:
                        if getattr(entry, "model_id", None) == self.session.model:
                            manager.hold_loaded(entry)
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
                    manager.hold_loaded(entry)
                    return eng

        # Single engine
        engine = self.registry.get_engine()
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
        "conversation.item.retrieve",
        "conversation.item.delete",
        "conversation.item.truncate",
    }
)


_EVENT_HANDLERS = {
    "session.update": RealtimeSession._handle_session_update,
    "conversation.item.create": RealtimeSession._handle_conversation_item_create,
    "conversation.item.retrieve": RealtimeSession._handle_conversation_item_retrieve,
    "conversation.item.delete": RealtimeSession._handle_conversation_item_delete,
    "conversation.item.truncate": RealtimeSession._handle_conversation_item_truncate,
    "response.create": RealtimeSession._handle_response_create,
    "response.cancel": RealtimeSession._handle_response_cancel,
    "input_audio_buffer.append": RealtimeSession._handle_input_audio_buffer_append,
    "input_audio_buffer.commit": RealtimeSession._handle_input_audio_buffer_commit,
    "input_audio_buffer.clear": RealtimeSession._handle_input_audio_buffer_clear,
    "output_audio_buffer.clear": RealtimeSession._handle_output_audio_buffer_clear,
}
