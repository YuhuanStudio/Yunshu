"""The voice a Realtime session speaks with, for a TTS model that clones from a reference recording.

A saved voice (``/v1/audio/voices``) named by ``session.voice`` is its reference. A model without built-in voices
and no saved voice named would pick a new speaker for every reply: the first complete reply becomes the session's
reference, so one session keeps one voice.
"""

from __future__ import annotations

import contextlib
import os
import tempfile

from .heard_audio import wav_of

SAVED_PREFIX = "voice_"
# the reference is read again before every sentence: 17 s cost 8 to 32 % more per sentence than 3 s. One shorter
# than this (an interrupted or one-word first reply) is lengthened, never past MAX_SECONDS
GOOD_SECONDS = 3.0
MAX_SECONDS = 6.0


def voice_id(value: object) -> object:
    """``{"id": "voice_…"}`` as its id; anything else as given."""
    if isinstance(value, dict) and set(value) == {"id"}:
        return value["id"]
    return value


def is_saved(value: object) -> bool:
    return isinstance(value, str) and value.startswith(SAVED_PREFIX)


class SessionVoice:
    """One session's reference: kept from the first reply that can serve as one."""

    def __init__(self) -> None:
        self.path: str | None = None
        self.text = ""
        self.seconds = 0.0  # length of the reference

    @staticmethod
    def wanted(engine: object, voice: str | None) -> bool:
        """True for the default voice on a model that has no voices of its own but can clone one."""
        blocker = getattr(engine, "clone_blocker", None)
        return (
            getattr(engine, "has_named_voices", True) is False
            and voice in (None, "", "alloy")
            and callable(blocker)
            and blocker("transcript") is None
        )

    def keep(self, pcm: bytes, rate: int, text: str, *, least_s: float = 1.0) -> None:
        """Speech of one speaker, said to its end; too short or too long (the enrollment's 60 s) is no
        reference."""
        samples = len(pcm) // 2
        if self.path or not text or not least_s * rate <= samples <= 60 * rate:
            return
        fd, path = tempfile.mkstemp(suffix=".wav")
        with os.fdopen(fd, "wb") as f:
            f.write(wav_of(pcm, rate))
        self.path, self.text, self.seconds = path, text, samples / rate

    def replace(self, pcm: bytes, rate: int, text: str) -> None:
        """A longer recording of the same speaker takes the reference's place."""
        if rate <= len(pcm) // 2 <= 60 * rate and text:
            self.close()
            self.keep(pcm, rate, text)

    def arguments(self) -> dict:
        return {"ref_audio": self.path, "ref_text": self.text} if self.path else {}

    def close(self) -> None:
        if self.path:
            with contextlib.suppress(OSError):
                os.unlink(self.path)
            self.path, self.seconds = None, 0.0
