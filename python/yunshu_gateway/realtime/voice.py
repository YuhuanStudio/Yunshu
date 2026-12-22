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

    def keep(self, pcm: bytes, rate: int, text: str) -> None:
        """The audio of a reply spoken to its end; too short or too long (the enrollment's 60 s) is no
        reference."""
        if self.path or not text or not rate <= len(pcm) // 2 <= 60 * rate:
            return
        fd, path = tempfile.mkstemp(suffix=".wav")
        with os.fdopen(fd, "wb") as f:
            f.write(wav_of(pcm, rate))
        self.path, self.text = path, text

    def arguments(self) -> dict:
        return {"ref_audio": self.path, "ref_text": self.text} if self.path else {}

    def close(self) -> None:
        if self.path:
            with contextlib.suppress(OSError):
                os.unlink(self.path)
            self.path = None
