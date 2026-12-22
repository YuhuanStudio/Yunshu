"""Semantic turn detection for a Realtime session: ATD events drive speech start/stop, barge-in and drafts.

``turn_detection.type = "semantic_vad"`` feeds the session's 16 kHz input (before noise reduction: loudness is a
signal for the detector) to the Fish ATD model and turns its decoded events into session actions
(``SemanticActions``). An *eager* turn end starts a held draft: the user turn is transcribed and the reply is
generated at once, but every response/conversation event is held back until the turn really ends (released) or the
user resumes (dropped without a trace on the wire or in the conversation).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from yunshu_engine import settings

from . import executor
from .events import RealtimeEvent
from .semantic_actions import SemanticActions

if TYPE_CHECKING:
    from .session import RealtimeSession

logger = logging.getLogger(__name__)

DETECTOR_RATE = 16000
# ATD flags a turn at 320 ms chunk granularity, a few chunks after speech began: keep this much audio ahead of the
# detection point so the head of the utterance reaches ASR.
LEAD_MS = 1280
# Event types a held draft keeps back; everything else (session.updated, errors of other requests, the speech
# events themselves) goes out at once.
_HELD_PREFIXES = (
    "response.",
    "conversation.item.",
    "input_audio_buffer.committed",
    "output_audio_buffer.",
    "rate_limits.",
)

_model_lock = threading.Lock()
_model_cache: dict[str, tuple[Any, dict, Any] | None] = {}
_users: set[int] = set()  # sessions holding a detector (event loop only)
_detectors: weakref.WeakSet = weakref.WeakSet()  # for the memory ledger
_weights_bytes = 0


def _held_bytes() -> int:
    held = sum(getattr(d, "state_bytes", lambda: 0)() for d in list(_detectors))
    return _weights_bytes + held


def _list_in_ledger(detector: object) -> None:
    """The turn model's weights and every session's state have an owner in the memory ledger."""
    from yunshu_engine.memory_ledger import get_ledger

    with contextlib.suppress(
        TypeError
    ):  # a test's stand-in cannot be referenced weakly
        _detectors.add(detector)
    get_ledger().register_source(
        "realtime:turn_model", "turn_model", _held_bytes, evictable=False
    )


def is_vad_type(td: object) -> bool:
    """A turn_detection dict whose audio is analysed (server_vad or semantic_vad)."""
    return isinstance(td, dict) and td.get("type") in ("server_vad", "semantic_vad")


def holds(event: dict) -> bool:
    t = event.get("type")
    return isinstance(t, str) and t.startswith(_HELD_PREFIXES)


def load_turn_model():
    """``(weights, metadata, calibration)`` of the configured ATD checkpoint, loaded once per process; None when
    the setting is unset or the load failed (the session then uses the energy VAD). Runs on the MLX thread."""
    path = settings.get("YUNSHU_REALTIME_TURN_MODEL")
    if not path:
        return None
    key = str(path)
    with _model_lock:
        if key in _model_cache:
            return _model_cache[key]
        try:
            from yunshu_engine.turn_detect.audio_mel import MelCalibration
            from yunshu_engine.turn_detect.loader import load_checkpoint

            weights, metadata = load_checkpoint(path)
            calibration = MelCalibration.load(Path(path) / "mel_calibration.json")
            loaded: tuple[Any, dict, Any] | None = (weights, metadata, calibration)
            global _weights_bytes
            from mlx.utils import tree_flatten

            _weights_bytes = sum(
                a.nbytes for _, a in tree_flatten(weights.parameters())
            )
            logger.info("Realtime turn model loaded: %s", key)
        except Exception:
            logger.error(
                "ATD turn model %s failed to load; using the energy VAD",
                key,
                exc_info=True,
            )
            loaded = None
        _model_cache[key] = loaded
        return loaded


def make_detector():
    """A fresh per-session detector over the shared weights, or None. Runs on the MLX thread."""
    loaded = load_turn_model()
    if loaded is None:
        return None
    from yunshu_engine.turn_detect.detector import TurnDetector

    weights, metadata, calibration = loaded
    return TurnDetector(weights, metadata, calibration)


@dataclass
class Draft:
    """One held draft: what to roll back on drop, the events held, the lane job that built it."""

    held: list[dict] = field(default_factory=list)
    saved_ids: set[str] = field(default_factory=set)
    saved_user_audio: tuple[bytes, int] | None = None
    created: bool = False
    item_id: str = ""


class SemanticTurn:
    """Per-session semantic turn detection; every method runs on the event loop except the detector call."""

    sleep_after_s = 180.0  # of audio
    chunk_s = 0.32  # one detector chunk
    quiet_rms = 33.0  # of 16-bit samples, -60 dBFS: nothing under it wakes
    wake_over_room = 2.0  # +6 dB over the room as it was

    def __init__(self, session: RealtimeSession, detector_factory=make_detector):
        self._asleep = False
        self._room: float | None = None
        self.s = session
        self._factory = detector_factory
        self.detector: Any = None
        self.failed = False
        self.refused = False  # no place was free; asked again between turns
        self.actions = SemanticActions()
        self.draft: Draft | None = None
        self._hold: list[dict] | None = None
        self._play_until = 0.0
        self._lin_state: tuple | None = None
        self.last_actions: tuple[str, ...] = ()

    # ── lifecycle ──

    async def ensure(self) -> bool:
        if self.detector is not None:
            return True
        if self.failed:
            return False
        if self.refused and self.s._vad_speaking:
            return False  # not in the middle of a turn the energy VAD has begun
        limit = int(settings.get("YUNSHU_REALTIME_TURN_SESSIONS"))
        if limit and id(self) not in _users and len(_users) >= limit:
            if not self.refused:
                self.refused = True
                logger.warning(
                    "semantic_vad: %d sessions already use the turn model "
                    "(YUNSHU_REALTIME_TURN_SESSIONS); this one uses the energy VAD",
                    len(_users),
                )
                await self.s._energy_vad_notice(limit)
            return False
        _users.add(id(self))
        det = await executor.run_on_mlx(self._factory)
        if det is None:
            _users.discard(id(self))
            self.failed = True
            logger.warning(
                "turn_detection.type=semantic_vad without a usable ATD model: using the energy VAD"
            )
            return False
        self.detector = det
        _list_in_ledger(det)
        return True

    def sleeps(self, pcm: bytes, rate: int, *, busy: bool) -> bool:
        """True while this session's detector is released: it had heard no speech for ``sleep_after_s`` (its own
        verdict, so a quiet but open microphone counts), and its state and place were given back. A sound clearly
        above the level the room had then wakes it (``ensure`` makes a fresh detector). ``busy``: a turn or a
        reply is in progress, which keeps it."""
        samples = np.frombuffer(pcm, "<i2").astype(np.float64)
        if not samples.size:
            return self._asleep
        level = float(np.sqrt(np.mean(samples**2)))
        if self._asleep:
            if level <= max(self.quiet_rms, self.wake_over_room * (self._room or 0.0)):
                return True
            self._asleep = False
            return False
        if self._room is None:
            self._room = level
        else:  # the room's level, followed over some seconds
            weight = min(1.0, samples.size / rate / 10.0)
            self._room += weight * (level - self._room)
        silent_s = getattr(self.detector, "no_onset", 0) * self.chunk_s
        if (
            silent_s < self.sleep_after_s
            or busy
            or self.draft is not None
            or self.playing()
        ):
            return False
        self.actions.reset()
        self.close()
        self._asleep = True
        return True

    def close(self) -> None:
        """The session ended: its detector state goes and the next session may have its place."""
        self.detector = None
        _users.discard(id(self))

    def reset(self) -> None:
        """The input buffer was cleared or overflowed: forget the open turn (a held draft is dropped)."""
        self.actions.reset()
        if self.draft is not None:
            self.s._lane_run(self._drop(self.draft))
            self.draft = None

    def keep(self, item_id: str) -> None:
        """An item the client added: dropping a held draft must not take it along."""
        if self.draft is not None:
            self.draft.saved_ids.add(item_id)

    # ── playback clock (the ATD ``playing`` bit) ──

    def observe(self, event: dict) -> None:
        t = event.get("type")
        if t == "response.audio.delta":
            now = time.monotonic()
            nbytes = len(event.get("delta") or "") * 3 // 4
            per_ms = 8 if "g711" in str(self.s.session.output_audio_format) else 48
            self._play_until = max(self._play_until, now) + nbytes / per_ms / 1000.0
        elif t in (
            "response.done",
            "output_audio_buffer.cleared",
            "conversation.item.truncated",
        ) and (
            t != "response.done"
            or (event.get("response") or {}).get("status") == "cancelled"
        ):
            self._play_until = 0.0

    def playing(self) -> bool:
        return time.monotonic() < self._play_until

    # ── hold ──

    def hold_event(self, event: dict) -> bool:
        """True when a held draft kept ``event`` back."""
        if self._hold is None or not holds(event):
            return False
        self._hold.append(event)
        if event.get("type") == "response.created":
            resp = event.get("response") or {}
            self.s._resp_audio = "audio" in (resp.get("modalities") or [])
        return True

    # ── audio in ──

    async def feed(self, pcm: bytes) -> None:
        """``pcm``: decoded PCM16 at the session input rate, before noise reduction."""
        s = self.s
        rate = 8000 if "g711" in str(s.session.input_audio_format).lower() else 24000
        pcm16k = s._resample_pcm16_linear(pcm, rate, DETECTOR_RATE, "_atd_lin_state")
        if not pcm16k:
            return
        samples = np.frombuffer(pcm16k, "<i2").astype(np.float32) / 32768.0
        playing = self.playing() or (
            s._active_response is not None
            and not s._active_response.done()
            and self.draft is None
        )
        chunks = await executor.run_on_mlx(self.detector.append, samples, playing)
        td = s.session.turn_detection or {}
        create = (
            bool(td.get("create_response", True)) and s._secret_kind != "transcription"
        )
        for chunk in chunks:
            acts = self.actions.step(
                chunk.decoded,
                getattr(chunk, "rule", None),
                playing=playing,
                create_response=create,
            )
            self.last_actions = acts
            if acts:
                await self._perform(acts, td, create)

    # ── actions ──

    def _pos_ms(self, offset: int) -> int:
        s = self.s
        per_ms = 16 if "g711" in str(s.session.input_audio_format).lower() else 48
        return (s._audio_origin + offset) // per_ms

    async def _perform(self, acts: tuple[str, ...], td: dict, create: bool) -> None:
        s = self.s
        per_ms = 16 if "g711" in str(s.session.input_audio_format).lower() else 48
        for act in acts:
            if act == "speech_started":
                if not s._vad_speaking:
                    s._vad_speaking = True
                    s._vad_speech_start_offset = max(
                        0, len(s._audio_buffer) - LEAD_MS * per_ms
                    )
                    s._vad_silence_bytes = 0
                    s._vad_speech_bytes = 0
                    s._barge_in_fired = (
                        True  # no debounce: the model ruled out backchannels
                    )
                    s._cancel_idle_timer()
                    if s._pending_user_item_id is None:
                        s._pending_user_item_id = f"item_{uuid.uuid4().hex[:8]}"
                    await s.send_event(
                        _event(
                            RealtimeEvent.INPUT_AUDIO_BUFFER_SPEECH_STARTED,
                            audio_start_ms=self._pos_ms(s._vad_speech_start_offset),
                            item_id=s._pending_user_item_id,
                        )
                    )
            elif act == "interrupt":
                resp = s._active_response
                if (
                    td.get("interrupt_response", True)
                    and resp is not None
                    and not resp.done()
                ):
                    await s._cut_playback()
                    await s._handle_response_cancel({})
                elif td.get("interrupt_response", True):
                    await s._cut_playback()
            elif act == "speech_stopped":
                s._vad_speaking = False
                await s.send_event(
                    _event(
                        RealtimeEvent.INPUT_AUDIO_BUFFER_SPEECH_STOPPED,
                        audio_end_ms=self._pos_ms(len(s._audio_buffer)),
                        item_id=s._pending_user_item_id,
                    )
                )
            elif act == "start_draft":
                self._begin_draft()
            elif act == "drop_draft":
                if self.draft is not None:
                    draft, self.draft = self.draft, None
                    s._lane_run(self._drop(draft))
            elif act == "release_draft":
                done, self.draft = self.draft, None
                if done is not None:
                    end = s._audio_origin + len(s._audio_buffer)  # of the turn
                    s._lane_run(self._release(done, end))
            elif act == "generate":
                # also while a reply runs (interrupt_response off): it is answered after it
                snap = s._take_commit_snapshot(vad_trim=True)
                s._lane_run(s._auto_commit_and_respond(snap, respond=True))
            elif (
                act == "commit"
                and "generate" not in acts
                and "release_draft" not in acts
            ):
                snap = s._take_commit_snapshot(vad_trim=True)
                s._lane_run(s._auto_commit_and_respond(snap, respond=False))

    # ── held draft ──

    def _snapshot_copy(self) -> tuple[bytes, str]:
        """The audio a draft commits, without consuming the buffer (the turn may resume)."""
        s = self.s
        audio = bytes(s._audio_buffer)
        start_offset = s._vad_speech_start_offset
        rate = 8000 if "g711" in str(s.session.input_audio_format).lower() else 24000
        pad = (
            int(
                (s.session.turn_detection or {}).get("prefix_padding_ms", 300)
                / 1000
                * rate
            )
            * 2
        )
        start = max(0, start_offset - pad)
        if 0 < start < len(audio):
            audio = audio[start:]
        if s._pending_user_item_id is None:
            s._pending_user_item_id = f"item_{uuid.uuid4().hex[:8]}"
        return audio, s._pending_user_item_id

    def _begin_draft(self) -> None:
        s = self.s
        resp = s._active_response
        if self.draft is not None:
            return
        if resp is not None and not resp.done():
            self.actions.draft = False  # so the turn end generates, after the reply
            return
        audio, item_id = self._snapshot_copy()
        if not audio:
            self.actions.draft = False
            return
        draft = Draft(
            saved_ids={it.item_id for it in s.conversation.items},
            saved_user_audio=s._last_user_audio,
            item_id=item_id,
        )
        self.draft = draft
        s._lane_run(self._build(draft, audio, item_id))

    async def _build(self, draft: Draft, audio: bytes, item_id: str) -> None:
        s = self.s
        self._hold = draft.held
        created = await s._handle_input_audio_buffer_commit(
            {"_snapshot": (audio, item_id)}, vad_trim=True
        )
        from . import response_omni

        omni = (
            response_omni._omni_realtime_active(s.registry)
            and s._last_user_audio is not None
        )
        if created or omni:
            draft.created = True
            await s._handle_response_create({"type": "response.create", "response": {}})

    async def _drop(self, draft: Draft) -> None:
        """Forget a draft: stop its generation, discard its events, restore the conversation."""
        s = self.s
        task = s._active_response
        if draft.created and task is not None and not task.done():
            if s._cancel_event is not None:
                s._cancel_event.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if self._hold is draft.held:
            self._hold = None
        draft.held.clear()
        s.conversation.items[:] = [
            it for it in s.conversation.items if it.item_id in draft.saved_ids
        ]
        s._last_user_audio = draft.saved_user_audio
        s._response_done_emitted = False
        s._active_response = None
        s._active_modalities = []

    async def _release(self, draft: Draft, end: int) -> None:
        """The turn really ended: the held events go out in order, the draft's audio is consumed."""
        s = self.s
        s._drop_audio(max(0, end - s._audio_origin))  # later audio is the next turn's
        s._vad_silence_bytes = 0
        s._vad_speech_start_offset = 0
        s._pending_user_item_id = None
        s._reset_silero()
        while draft.held:
            event = draft.held.pop(0)
            await s._send_unheld(event)
        if self._hold is draft.held:
            self._hold = None


def _event(event_type, **fields) -> dict:
    from . import events

    return events._event(event_type, **fields)
