"""One spoken turn transcribed while it is spoken: its audio goes to the transcriber as it arrives and every piece of
text goes to the client at once. The committed turn takes the result (``RealtimeSession._transcribe_with_deltas``)."""

from __future__ import annotations

import asyncio
import logging

from yunshu_engine.asr_live import LiveAudio

logger = logging.getLogger(__name__)


class LiveTurn:
    def __init__(self, engine, rate: int, start: int, send_delta) -> None:
        self.audio = LiveAudio(rate)
        self.fed = start  # bytes of the session's audio timeline already given to the transcriber
        self.sent = ""
        self._send_delta = send_delta
        self._pieces: asyncio.Queue[str | None] = asyncio.Queue()
        self.task = asyncio.create_task(self._run(engine))

    def feed(self, buffer: bytearray, origin: int) -> None:
        """What ``buffer`` (starting at ``origin`` on the timeline) holds beyond what was already fed."""
        piece = bytes(buffer[max(0, self.fed - origin) :])
        self.fed = max(self.fed, origin + len(buffer))
        self.audio.feed(piece)

    async def _run(self, engine) -> str | None:
        sender = asyncio.create_task(self._send())
        try:
            text: str | None = await engine.transcribe_live(
                self.audio, self._pieces.put_nowait
            )
        except asyncio.CancelledError:
            sender.cancel()
            raise
        except Exception as e:  # noqa: BLE001 - the committed audio is transcribed the plain way then
            logger.warning("live transcription failed: %s", e, exc_info=True)
            text = None
        self._pieces.put_nowait(None)
        await sender
        return text

    async def _send(self) -> None:
        while (piece := await self._pieces.get()) is not None:
            if not self.sent:
                piece = piece.lstrip()
            if piece:
                await self._send_delta(piece)
                self.sent += piece

    async def finish(self) -> str | None:
        """The turn is over: the transcript, or None when it has to be made from the whole audio."""
        self.audio.close()
        text: str | None = await self.task
        return text

    def cancel(self) -> None:
        self.audio.close()
        self.task.cancel()
