"""What a chat checkpoint can sense and answer with, read from its parts; and how much of that the engine serves today.

The one source for modalities. A model's *kind* ("chat", "vlm", "omni") is a word for people and follows from this, never the
other way round: with the kind first and the modalities guessed from it, MiniCPM-o 5.5 (sees, hears, speaks, listens while it
speaks) was "a vision model that answers in text", because its speech part is not called ``talker_config``.

Two answers, both needed: what the checkpoint holds, and what this engine can do with it. A request is held to the second; a
person choosing a model wants the first, and why the rest is missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# The part of a config that means "it has this". A name on the left of ``=`` in a checkpoint's own config, at its top level or
# inside a wrapper (``thinker_config``).
_EYES = (
    "vision_config",
    "image_token_id",
    "image_token_index",
    "vision_tower",
    "visual",
)
_EARS = ("audio_config", "sound_config", "audio_tower")
_VOICE = (
    "talker_config",
    "tts_config",
)  # Qwen-Omni's talker, MiniCPM-o's speech head
_CLIPS = ("video_token_id", "video_token_index", "video_context_token_id")
# A checkpoint trained to listen while it speaks says so with its slot protocol.
_FULL_DUPLEX = ("duplex_slot_protocol",)

# How a clip's place in the prompt is known; ears without it cannot be fed through a chat message.
_CLIP_SLOT = ("audio_token_id", "audio_token_index", "sound_config")

# The voices the engine has a path for (``/v1/omni/speech/stream``). A checkpoint with another one answers in text here.
# MiniCPM-o 5.5 speaks when its sound decoder and voices lie beside the weights (scripts/convert_minicpm_voice.py)
_VOICE_SERVED = ("talker_config", "yunshu_speech")


@dataclass(frozen=True)
class Senses:
    """``inputs`` / ``outputs``: what the checkpoint holds. ``served_*``: what a request may ask of this engine."""

    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    full_duplex: bool
    served_inputs: tuple[str, ...]
    served_outputs: tuple[str, ...]
    served_full_duplex: bool = False

    @property
    def speaks(self) -> bool:
        return "audio" in self.outputs

    def missing(self) -> list[str]:
        """What the checkpoint can do and the engine does not yet: "audio input", "audio output", "full duplex"."""
        out = [f"{m} input" for m in self.inputs if m not in self.served_inputs]
        out += [f"{m} output" for m in self.outputs if m not in self.served_outputs]
        if self.full_duplex and not self.served_full_duplex:
            out.append("full duplex")
        return out


def _levels(config: dict) -> list[dict]:
    """The config itself and the sub-configs a multimodal wrapper nests its parts in."""
    return [config, *(v for v in config.values() if isinstance(v, dict))]


def _has(config: dict, names: tuple[str, ...]) -> bool:
    return any(
        level.get(name) not in (None, False, {})
        for level in _levels(config)
        for name in names
    )


def sees(config: dict) -> bool:
    return _has(config, _EYES)


def hears(config: dict) -> bool:
    return _has(config, _EARS)


def turn_detector(config: dict, path: Path | None = None) -> bool:
    """A part of a voice session, not a model anyone chats with: it hears the call and says whose turn it is. As
    published its config says so; our conversion has no config.json and writes ``yunshu_atd.json``."""
    if isinstance(config.get("turn_detection"), dict):
        return True
    return path is not None and (path / "yunshu_atd.json").is_file()


def of(config: dict, *, clip_processor: bool = False) -> Senses:
    """The senses of a chat checkpoint. ``clip_processor``: it ships a video preprocessor file (some configs name no token)."""
    eyes, ears, voice = sees(config), hears(config), _has(config, _VOICE)
    inputs = (
        "text",
        *(("image",) if eyes else ()),
        *(("audio",) if ears else ()),
        *(("video",) if clip_processor or _has(config, _CLIPS) else ()),
    )
    return Senses(
        inputs=inputs,
        outputs=("text", "audio") if voice else ("text",),
        full_duplex=_has(config, _FULL_DUPLEX),
        # the talk is spoken with the sound decoder and voices that lie beside the weights
        served_full_duplex=_has(config, _FULL_DUPLEX)
        and _has(config, ("yunshu_speech",)),
        served_inputs=tuple(
            m for m in inputs if m != "audio" or _has(config, _CLIP_SLOT)
        ),
        served_outputs=("text", "audio") if _has(config, _VOICE_SERVED) else ("text",),
    )
