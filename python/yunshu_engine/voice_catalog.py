"""The voices of a speech model and what is known about each, read from the model's folder.

Facts come from the makers' own documents (``data/voice_facts.json`` names the source of each table) or are measured
from the sound (``pitch``, marked as measured). What a maker does not say is left out; nothing is read off a name.
No MLX import: a model that is not loaded answers too.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# What a model that is given a voice description is told for these names when the request describes none
PRESET_DESCRIPTIONS = {
    "chelsie": "A cheerful young female voice with clear pronunciation",
    "ethan": "A calm young male voice with warm tone",
    "aiden": "A neutral young voice with moderate pace",
}
PRESET_VOICES = ["alloy", "chelsie", "ethan", "aiden"]

# OpenAI's stock voice names, mapped onto the closest Kokoro voice pack
OPENAI_VOICE_ALIASES = {
    "alloy": "af_alloy",
    "echo": "am_echo",
    "fable": "bm_fable",
    "onyx": "am_onyx",
    "nova": "af_nova",
    "shimmer": "af_sky",
    "ash": "am_adam",
    "ballad": "bf_emma",
    "coral": "af_bella",
    "sage": "af_sarah",
    "verse": "am_michael",
    "marin": "af_sky",
    "cedar": "am_adam",
}

# a median pitch outside this band says which gender a recording is; inside it, nothing is said
CLEAR_MALE_HZ = 125
CLEAR_FEMALE_HZ = 200

# model types whose speaker is whatever they sample unless given a recording
_SAMPLED = ("fish_qwen3_omni", "fish_drama3", "voxcpm", "voxcpm2")


@lru_cache(maxsize=1)
def facts_table() -> dict[str, Any]:
    path = Path(__file__).parent / "data" / "voice_facts.json"
    table: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return table


def _config(path: Path) -> dict[str, Any]:
    try:
        got = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def voice_packs(path: Path) -> list[str]:
    return sorted(f.stem for f in (path / "voices").glob("*.safetensors"))


def family_of(model_path: str | Path) -> str | None:
    """Which table of facts, or way of speaking, a model folder is. None for a folder that is no known speech model."""
    path = Path(model_path)
    config = _config(path)
    kind = str(config.get("model_type") or "")
    name = path.name.lower()
    if (config.get("yunshu_speech") or {}).get("voices"):
        return "reference"
    if kind == "qwen3_tts":
        variant = config.get("tts_model_type")
        return {"custom_voice": "qwen3_tts", "voice_design": "design"}.get(
            str(variant), "sampled"
        )
    if (config.get("talker_config") or {}).get("speaker_id"):
        return "qwen3_omni"
    if "istftnet" in config and voice_packs(path):
        return "kokoro"
    if kind == "llama" and "orpheus" in name:
        return "orpheus"
    if kind == "sesame" or "csm-" in name:
        return "csm"
    if kind in _SAMPLED or "voxcpm" in name:
        return "sampled"
    return None


def display_name(voice: str, family: str) -> str:
    if family == "kokoro" and "_" in voice:
        voice = voice.split("_", 1)[1]
    return " ".join(part[:1].upper() + part[1:] for part in voice.split("_"))


def _pitch(hz: float | None) -> dict[str, Any] | None:
    from .voice_pitch import pitch_band

    if not hz:
        return None
    return {"band": pitch_band(hz), "hz": round(hz), "measured": True}


@lru_cache(maxsize=64)
def _recorded_pitch(path: str, mtime: float) -> float | None:
    from .voice_pitch import median_pitch

    try:
        import soundfile as sf

        samples, rate = sf.read(path, dtype="float32")
    except Exception:  # noqa: BLE001 - no reader or no file: the pitch is simply not known
        logger.debug("no pitch from %s", path, exc_info=True)
        return None
    return median_pitch(samples, rate)


def _entry(voice: str, family: str, table: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": voice,
        "kind": "builtin",
        "name": display_name(voice, family),
    }
    if family == "kokoro":
        if names := [k for k, v in OPENAI_VOICE_ALIASES.items() if v == voice]:
            out["aliases"] = names
    if not table:
        return out
    known = table["voices"].get(voice.lower())
    if known is None:
        return out
    out.update(known)
    out["source"] = table["source"]
    if "speaks" in table:
        out["speaks"] = table["speaks"]
    hz = table.get("measured_hz", {}).get(voice.lower())
    if pitch := _pitch(hz):
        out["pitch"] = pitch
    return out


def _reference_voices(path: Path, config: dict[str, Any]) -> list[dict[str, Any]]:
    """A checkpoint that speaks after recordings it ships: one voice per recording, plus ``alloy`` for the first."""
    speech = config.get("yunshu_speech") or {}
    recordings = speech.get("reference_voices") or {}
    out: list[dict[str, Any]] = []
    for voice in sorted(str(v).lower() for v in speech.get("voices") or {}):
        entry: dict[str, Any] = {
            "id": voice,
            "kind": "reference",
            "name": display_name(voice, "reference"),
        }
        # the maker names each reference recording after its language
        if voice in ("zh", "en"):
            entry["languages"] = [voice]
        file = next(
            (path / n for k, n in recordings.items() if k.lower() == voice), None
        )
        if file is not None and file.is_file():
            hz = _recorded_pitch(str(file), file.stat().st_mtime)
            if pitch := _pitch(hz):
                entry["pitch"] = pitch
            # the maker names no gender; it is said only where the recording leaves no doubt
            if hz and not CLEAR_MALE_HZ < hz < CLEAR_FEMALE_HZ:
                entry["gender"] = "female" if hz >= CLEAR_FEMALE_HZ else "male"
                entry["gender_measured"] = True
        out.append(entry)
    if out:
        out.insert(
            0,
            {"id": "alloy", "kind": "alias", "name": "Alloy", "alias_of": out[0]["id"]},
        )
    return out


def named_voices(model_path: str | Path) -> list[str] | None:
    """The voice names a model takes, ``[]`` for one with none of its own, None when the folder does not say."""
    catalog = voices_of(model_path)
    return None if catalog is None else [v["id"] for v in catalog]


def voices_of(model_path: str | Path) -> list[dict[str, Any]] | None:
    path = Path(model_path)
    family = family_of(path)
    if family is None:
        return None
    config = _config(path)
    tables = facts_table()
    if family == "sampled":
        return []
    if family == "reference":
        return _reference_voices(path, config)
    if family == "design":
        out = []
        for voice in PRESET_VOICES:
            entry: dict[str, Any] = {
                "id": voice,
                "kind": "preset",
                "name": display_name(voice, family),
            }
            if text := PRESET_DESCRIPTIONS.get(voice):
                entry["description"] = {"code": f"preset.{voice}", "text": text}
            out.append(entry)
        return out
    table = tables[family]
    if family == "kokoro":
        names = voice_packs(path)
    elif family == "qwen3_tts":
        names = list((config.get("talker_config") or {}).get("spk_id") or {})
    elif family == "qwen3_omni":
        names = list((config.get("talker_config") or {}).get("speaker_id") or {})
    else:
        names = list(table["voices"])
    return [
        _entry(str(v).lower() if family != "kokoro" else v, family, table)
        for v in names
    ]
