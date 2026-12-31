"""Captions of a live talk: the words of what the person says, written by the served speech recognition beside it.

The talking model hears by itself and writes down only what it says. A client that asks for input transcription with a
model (OpenAI Realtime's ``input_audio_transcription.model``) gets the usual user items and transcription events: the
sound the talk hears is cut where it falls quiet, and each stretch goes through the transcriber the way a turn of the
ordinary Realtime session does. Recognition waits while the talk computes a second, so it falls behind rather than
holding it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import uuid

from yunshu_engine.vad import EnergyVAD

from . import audio_codec
from .conversation import ConversationItem

logger = logging.getLogger(__name__)

RATE = 16000  # what the talk hears
FRAME = RATE * 30 // 1000 * 2  # bytes of one 30 ms frame
LEAD = (
    FRAME * 10
)  # sound kept from before the voice was noticed, so that the first syllable is in it
QUIET_MS = 700  # this long without a voice ends a stretch
LONGEST = RATE * 2 * 20  # and a stretch is cut after 20 s of talking without a pause
WAITING = 8  # stretches that may wait for the transcriber; an older one is dropped with a failed event


class Captions:
    def __init__(self, session, live) -> None:
        self.s, self.live = session, live
        self.vad = EnergyVAD(
            sample_rate=RATE, silence_duration_ms=QUIET_MS, speech_duration_ms=90
        )
        self.rest = bytearray()  # short of a frame
        self.lead = bytearray()
        self.heard = bytearray()  # the stretch being spoken
        self.speaking = False
        self.stretches: asyncio.Queue[tuple[str, bytes]] = asyncio.Queue()
        self.worker: asyncio.Task | None = None
        self.current: str | None = None

    async def feed(self, pcm: bytes) -> None:
        """The 16 kHz PCM16 the talk was just given."""
        self.rest += pcm
        while len(self.rest) >= FRAME:
            frame = bytes(self.rest[:FRAME])
            del self.rest[:FRAME]
            speech = self.vad.process_frame(frame, RATE).is_speech
            if speech and not self.speaking:
                self.speaking = True
                self.heard = bytearray(self.lead)
            if self.speaking:
                self.heard += frame
                if not speech or len(self.heard) >= LONGEST:
                    await self._end()
            self.lead += frame
            del self.lead[:-LEAD]

    async def _end(self) -> None:
        self.speaking = False
        sound, self.heard = bytes(self.heard), bytearray()
        item_id = f"item_{uuid.uuid4().hex[:24]}"
        while self.stretches.qsize() >= WAITING:
            old, _ = self.stretches.get_nowait()
            await self._failed(old, "captions_behind", "Captions fell behind the talk")
        item = ConversationItem(
            item_id,
            "message",
            role="user",
            content=[{"type": "input_audio", "transcript": None}],
        )
        item.status = "completed"
        self.s.conversation.add_item(item)
        await self.live.send("conversation.item.created", item=item.to_dict())
        self.stretches.put_nowait((item_id, sound))
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._work())

    async def _failed(
        self, item_id: str, code: str, message: str, kind: str = "server_error"
    ) -> None:
        await self.live.send(
            "conversation.item.input_audio_transcription.failed",
            item_id=item_id,
            content_index=0,
            error={"type": kind, "code": code, "message": message},
        )

    async def _yield_to_the_talk(self) -> None:
        while (row := self.live.row) is not None and not row.closed and row.ready:
            await asyncio.sleep(0.005)

    async def _work(self) -> None:
        while not self.stretches.empty():
            item_id, sound = self.stretches.get_nowait()
            self.current = item_id
            try:
                await self._write(item_id, sound)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - a caption that fails must not end the talk
                logger.warning("live captions failed: %s", exc, exc_info=True)
                with contextlib.suppress(Exception):
                    await self._failed(item_id, "transcription_failed", str(exc)[:200])
            self.current = None

    async def _write(self, item_id: str, sound: bytes) -> None:
        from .session import _asr_call, _wav_seconds

        await self._yield_to_the_talk()
        problem = await self.s._asr_ready()
        if problem is not None:
            await self.live.send(
                "conversation.item.input_audio_transcription.failed",
                item_id=item_id,
                content_index=0,
                error=problem,
            )
            return
        entry = self.s._transcriber_entry()
        asr = None if entry is None else entry.engine
        if asr is None:
            name = self.s._asr_named()[0]
            await self._failed(
                item_id,
                "model_not_found",
                f"Transcription model '{name}' not found",
                "invalid_request_error",
            )
            return
        words = self.s.session.input_audio_transcription or {}
        path = audio_codec._write_pcm16_wav(sound, RATE)
        try:
            kw = {}
            if words.get("language"):
                from . import executor

                if executor.accepts_language(asr.transcribe):
                    kw["language"] = words["language"]
            await self._yield_to_the_talk()
            text = await self.s._transcribe_with_deltas(
                item_id, _asr_call(asr.transcribe, path, kw), _wav_seconds(path)
            )
            if not text:
                # The shared helper emits nothing for silence; this path already announced its item.
                await self.live.send(
                    "conversation.item.input_audio_transcription.completed",
                    item_id=item_id,
                    content_index=0,
                    transcript="",
                    usage={"type": "duration", "seconds": round(_wav_seconds(path), 2)},
                )
            if self.s.conversation.has_item(item_id):
                self.s.conversation.get_item(item_id).content[0]["transcript"] = text
        finally:
            with contextlib.suppress(OSError):
                os.unlink(path)

    async def close(self, *, notify: bool = False) -> None:
        if self.worker is not None:
            self.worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.worker
        unfinished = [self.current] if self.current is not None else []
        while not self.stretches.empty():
            item_id, _ = self.stretches.get_nowait()
            unfinished.append(item_id)
        self.current = None
        if notify:
            for item_id in unfinished:
                await self._failed(
                    item_id, "captions_changed", "Caption configuration changed"
                )
        self.heard.clear()
        self.lead.clear()
        self.rest.clear()


def wanted(session) -> str | None:
    """The transcription model the live session names, or None: no captions."""
    words = getattr(session.session, "input_audio_transcription", None)
    name = words.get("model") if isinstance(words, dict) else None
    return name if isinstance(name, str) and name else None
