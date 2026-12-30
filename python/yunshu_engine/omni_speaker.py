"""The model's small half of a spoken answer; turn scheduling stays in OmniEngine.

Preparation and all turn methods run on the model's MLX thread. ``audio`` does one
bounded step, returns sound or None, and raises StopIteration after the final sound.
A turn owns its state; concurrent requests never share a decoder cache.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

logger = logging.getLogger(__name__)


WAIT_FOR_TEXT = object()


def thinker_ids(
    generated: list[int], max_new: int, eos: int, stops: set[int]
) -> list[int]:
    """Normalize the terminal token for a speaker after the driver's text row."""
    out = list(generated)
    if out and out[-1] in stops:
        out[-1] = eos
    elif len(out) < max_new:
        out.append(eos)
    return out


class SpokenTurn(Protocol):
    def feed(self, token: int, hidden: Any = None) -> None: ...
    def finish(self, generated: list[int]) -> None: ...
    def audio(self) -> Any: ...
    def close(self) -> None: ...


class Speaker(Protocol):
    sample_rate: int
    allow_draft: bool

    def voices(self) -> list[str]: ...
    def prepare(
        self,
        conversation: list[dict],
        with_tap: bool = True,
        voice: str | None = None,
    ) -> tuple: ...
    def turn(
        self,
        prepared: tuple,
        voice: str,
        *,
        limit: int,
        temperature: float,
        chunk_size: int,
    ) -> SpokenTurn: ...


def available(
    model: Any, checkpoint: str | None = None, config: dict | None = None
) -> bool:
    """A model with a native speech head (assets are checked when preparing speech)."""
    raw = config or _checkpoint_config(checkpoint)
    return bool(
        getattr(model, "has_talker", False)
        or getattr(getattr(model, "config", None), "tts_config", None)
        or raw.get("tts_config")
        or (raw.get("talker_config") and raw.get("enable_audio_output", True))
    )


def for_model(
    model: Any,
    processor: Any,
    runner: Any,
    checkpoint: str | None = None,
    prepare: Any = None,
) -> Speaker:
    from .arch.speakers import for_model as bind

    return bind(model, processor, runner, checkpoint, prepare)


# Qwen3-Omni Talker speakers (lowercased; the model raises NotImplementedError
# for anything else). Keep in sync with the model's talker_config.speaker_id.
_OMNI_SPEAKERS = {"ethan", "chelsie", "aiden"}
# Friendly aliases so an OpenAI-Realtime voice name (the default is "alloy")
# selects a real Talker speaker instead of crashing — rough gender match, else
# the engine default. This is a convenience map, not a fidelity claim.
_VOICE_ALIASES = {
    "alloy": "ethan",
    "echo": "ethan",
    "onyx": "ethan",
    "ash": "ethan",
    "ballad": "ethan",
    "sage": "ethan",
    "verse": "ethan",
    "fable": "ethan",
    "nova": "chelsie",
    "shimmer": "chelsie",
    "coral": "chelsie",
    "marin": "chelsie",
    "cedar": "ethan",
}


def speaker_names() -> list[str]:
    """The Talker speakers every Omni checkpoint carries (lowercased, sorted)."""
    return sorted(_OMNI_SPEAKERS)


def voice_alias_names() -> list[str]:
    """The OpenAI-style voice names that map onto a Talker speaker (sorted)."""
    return sorted(_VOICE_ALIASES)


def is_valid_speaker(value: str) -> bool:
    """Whether ``value`` names a Talker speaker or one of its voice aliases (case-insensitive)."""
    v = str(value).strip().lower()
    return v in _OMNI_SPEAKERS or v in _VOICE_ALIASES or v in {"zh", "en"}


def _resolve_speaker(
    requested: str | None,
    default: str,
    valid_speakers: set[str] = _OMNI_SPEAKERS,
) -> str:
    """Map a requested voice/speaker to a valid Talker speaker, falling back to
    ``default`` (never raising) so a stray voice name can't crash generation.

    ``valid_speakers`` is the model's own speaker set (lowercased); it defaults
    to the Qwen3-Omni set so the module-level helper stays usable without a
    loaded model, but ``OmniEngine`` passes the set it derived at load time so
    other Talker models with different speakers work too."""
    if not requested:
        return default
    key = requested.strip().lower()
    if key in valid_speakers:
        return key.capitalize()
    if key in _VOICE_ALIASES and _VOICE_ALIASES[key] in valid_speakers:
        return _VOICE_ALIASES[key].capitalize()
    logger.debug("Unknown omni speaker %r — using default %s", requested, default)
    return default


def _load_videos(conv: list[dict]) -> list[dict]:
    """The conversation with every ``video`` path read into the (T, C, H, W) frame array the video processor takes."""
    from mlx_vlm.utils import load_video

    out = []
    for msg in conv:
        parts = msg.get("content")
        if isinstance(parts, list) and any(
            p.get("type") == "video" and isinstance(p.get("video"), str) for p in parts
        ):
            parts = [
                {**p, "video": load_video(p["video"])[0]}
                if p.get("type") == "video" and isinstance(p.get("video"), str)
                else p
                for p in parts
            ]
            msg = {**msg, "content": parts}
        out.append(msg)
    return out


def _prepare_inputs(processor: Any, conv: list[dict]) -> Any:
    from .arch.speakers import prepare_talker

    return prepare_talker(processor, _load_videos(conv))


def _checkpoint_config(checkpoint):
    import json
    from pathlib import Path

    path = Path(checkpoint) / "config.json" if checkpoint else None
    return json.loads(path.read_text()) if path is not None and path.is_file() else {}
