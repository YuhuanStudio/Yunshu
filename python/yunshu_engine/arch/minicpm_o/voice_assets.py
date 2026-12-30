"""Checkpoint-local speech assets. Serving never downloads a codec or substitutes another voice."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VoiceAssets:
    flow: Path
    vocoder: Path
    voices: dict[str, Path]
    references: dict[str, Path]

    @classmethod
    def read(cls, checkpoint: Path) -> VoiceAssets:
        config = json.loads((checkpoint / "config.json").read_text())
        speech = config.get("yunshu_speech") or {}
        voices = speech.get("voices") or {}
        references = speech.get("reference_voices") or {}
        if (
            not speech.get("flow")
            or not speech.get("vocoder")
            or not voices
            or set(voices) != set(references)
        ):
            raise ValueError(
                "Native speech assets are missing: run scripts/convert_minicpm_voice.py "
                "with the release's token2wav files and reference voices beside this checkpoint"
            )
        if speech.get("sample_rate", 24000) != 24000:
            raise ValueError(
                "Native speech assets must use the release's 24000 Hz rate"
            )

        def local(name):
            path = (checkpoint / name).resolve()
            if not path.is_relative_to(checkpoint.resolve()) or not path.is_file():
                raise ValueError(
                    f"Native speech asset is missing or outside the checkpoint: {name}"
                )
            return path

        return cls(
            local(speech["flow"]),
            local(speech["vocoder"]),
            {name.lower(): local(path) for name, path in voices.items()},
            {name.lower(): local(path) for name, path in references.items()},
        )
