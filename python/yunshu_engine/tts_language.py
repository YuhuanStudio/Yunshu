"""The language a speech model reads its text in.

mlx-audio calls the parameter ``lang_code`` and every model has its own vocabulary for it; the API field is ``language``.
Kokoro takes one letter and reads everything as American English unless told otherwise: a Chinese voice with Chinese text
then says "Chinese letter" for every character.
"""

from __future__ import annotations

import re
from typing import Any

# ISO code, English name, Kokoro letter
_LANGUAGES = (
    ("en", "english", "a"),
    ("zh", "chinese", "z"),
    ("ja", "japanese", "j"),
    ("ko", "korean", None),
    ("es", "spanish", "e"),
    ("fr", "french", "f"),
    ("hi", "hindi", "h"),
    ("it", "italian", "i"),
    ("pt", "portuguese", "p"),
    ("de", "german", None),
    ("ru", "russian", None),
)
_BY_NAME = {n: row for row in _LANGUAGES for n in (row[0], row[1])}
_BY_NAME |= {"mandarin": _BY_NAME["zh"], "cmn": _BY_NAME["zh"]}
_KOKORO_VOICE = re.compile(r"([abefhijpz])[fm]_")
_KANA = re.compile(r"[぀-ヿ]")
_HAN = re.compile(r"[㐀-䶿一-鿿]")


def _known(language: str) -> tuple[str, str, str | None] | None:
    name = language.strip().lower().replace("_", "-")
    return _BY_NAME.get(name) or _BY_NAME.get(name.split("-")[0])


def _kokoro(voice: str | None, text: str, language: str | None) -> str:
    if language:
        name = language.strip().lower().replace("_", "-")
        if name in ("en-gb", "b", "british"):
            return "b"
        if len(name) == 1 and name in "abefhijpz":
            return name
        row = _known(name)
        if row is None or row[2] is None:
            raise ValueError(
                f"language {language!r} is not one this model speaks; it takes "
                + ", ".join(iso for iso, _, letter in _LANGUAGES if letter)
            )
        return row[2]
    named = _KOKORO_VOICE.match(voice or "")
    letter = named[1] if named else "a"
    if letter in "ab":  # an English reading has no sound for these scripts
        if _KANA.search(text):
            return "j"
        if _HAN.search(text):
            return "z"
    return letter


def lang_code(
    default: Any, voice: str | None, text: str, language: str | None
) -> str | None:
    """The ``lang_code`` to pass to a model whose ``generate`` has ``default`` for it, or None to leave the default."""
    if default == "a":
        return _kokoro(voice, text, language)
    if not language:
        return None
    if default == "auto":  # Qwen3-TTS takes English names
        row = _known(language)
        return row[1] if row else language.strip().lower()
    return language


def set_language(
    gen_kwargs: dict[str, Any], gen_params: Any, voice: str | None, text: str
) -> None:
    """Replace the request's ``language`` by what this model's ``generate`` (``gen_params``: its signature) takes."""
    language = gen_kwargs.get("language")
    if "language" not in gen_params:
        gen_kwargs.pop("language", None)
    if "lang_code" in gen_params and not gen_kwargs.get("lang_code"):
        code = lang_code(gen_params["lang_code"].default, voice, text, language)
        if code is not None:
            gen_kwargs["lang_code"] = code
