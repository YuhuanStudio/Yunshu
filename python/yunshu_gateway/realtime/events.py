"""Realtime wire events and the cancel token of one response."""

from __future__ import annotations

import asyncio
import logging
import uuid

logger = logging.getLogger(__name__)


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
