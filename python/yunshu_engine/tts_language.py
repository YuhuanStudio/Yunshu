"""The language a speech model reads its text in.

mlx-audio calls the parameter ``lang_code`` and every model has its own vocabulary for it; the API field is ``language``.
Kokoro (default ``"a"``) takes one letter and reads everything as American English unless told otherwise: a Chinese voice with
Chinese text then says "Chinese letter" for every character. Its Chinese, Japanese and espeak readers also cut a segment
at 510 phonemes without a word, and only the English one splits long text by itself.
"""

from __future__ import annotations

import logging
import re
from functools import cache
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
_KOKORO = "abefhijpz"
_KOKORO_VOICE = re.compile(rf"([{_KOKORO}])[fm]_")
_KANA = re.compile(r"[぀-ヿ]")
_HAN = re.compile(r"[㐀-䶿一-鿿]")
_LATIN_WORD = re.compile(r"[A-Za-zÀ-ɏ]+")
# characters of one segment, below the 510 phonemes a segment may have (a Chinese character is about 3.5 of them)
_SEGMENT = {"z": 80, "j": 80}
_SEGMENT_ESPEAK = 250
# extra length a digit counts for: a number is spoken as words, several times its written length
_DIGIT_WEIGHT = {"z": 1, "j": 1}
_DIGIT_WEIGHT_ESPEAK = 5
_SENTENCE = re.compile(r"(?:\d[.,](?=\d)|[^。！？；!?;.\n])*[。！？；!?;.\n]*")
_CLAUSE = re.compile(r"(?:\d,(?=\d)|[^，、：,:\s])*[，、：,:\s]*")


def _name(language: str) -> str:
    return language.strip().lower().replace("_", "-")


def _known(language: str) -> tuple[str, str, str | None] | None:
    name = _name(language)
    return _BY_NAME.get(name) or _BY_NAME.get(name.split("-")[0])


def _script(text: str) -> str | None:
    """The script most of the text is in: a word counts like a character, so one foreign word does not decide."""
    kana, han = len(_KANA.findall(text)), len(_HAN.findall(text))
    words = len(_LATIN_WORD.findall(text))
    if kana + han == 0:
        return "latin" if words else None
    if words > kana + han:
        return "latin"
    return "kana" if kana * 5 >= kana + han else "han"


def _kokoro(
    voice: str | None, text: str, language: str | None, context: str = ""
) -> str:
    named = _KOKORO_VOICE.match(voice or "")
    letter = named[1] if named else "a"
    if language and _name(language) not in ("auto", ""):
        name = _name(language)
        row = _known(name)
        if name in ("en-gb", "british"):
            letter = "b"
        elif len(name) == 1 and name in _KOKORO:
            letter = name
        elif row is not None and row[2] is not None:
            letter = row[2]
        else:
            raise ValueError(
                f"language {language!r} is not one this model speaks; it takes "
                + ", ".join(iso for iso, _, known in _LANGUAGES if known)
            )
    # a reader has no sounds for another script, whoever chose it
    script = _script(text)
    if script == "kana":
        return "j"
    if script == "han":
        # a kanji-only sentence of a Japanese reply stays Japanese
        return "j" if letter == "j" or _KANA.search(context) else "z"
    if script == "latin" and letter in "zj":
        return "a"
    return letter


@cache
def _log_ignored(language: str) -> None:
    logging.getLogger(__name__).warning(
        "TTS language %r ignored by this model", language
    )


def lang_code(
    default: Any,
    voice: str | None,
    text: str,
    language: str | None,
    context: str = "",
) -> str | None:
    """The ``lang_code`` to pass to a model whose ``generate`` has ``default`` for it, or None to leave the default."""
    if default == "a":
        return _kokoro(voice, text, language, context)
    row = _known(language) if language else None
    if row is None:
        name = _name(language or "")
        if name in ("", "auto"):
            return None
        if default == "en":
            # a model with more languages than the table has takes the ISO code; one without it says so
            return name.split("-")[0]
        _log_ignored(name)
        return None
    if default == "auto":  # Qwen3-TTS takes English names
        return row[1]
    if default == "en":  # ISO codes without a region
        return row[0]
    if default == "en_us" and row[0] != "en":
        return row[0]  # not English: the model must not read numbers as English words
    if language:
        _log_ignored(language)
    return None  # a vocabulary of its own (en_us, EN-US ...): the model still gets ``language``


def _size(text: str, weight: int) -> int:
    return len(text) + weight * sum(c.isdigit() for c in text)


def _inside_number(text: str, at: int) -> bool:
    """True when cutting before ``text[at]`` would break a number (between digits, or around its point or comma)."""
    before, after = text[at - 1], text[at]
    if before.isdigit():
        if after.isdigit():
            return True
        return after in ".," and text[at + 1 : at + 2].isdigit()
    return before in ".," and after.isdigit() and text[at - 2 : at - 1].isdigit()


def _cut(text: str, limit: int, weight: int):
    """``text`` in pieces of at most ``limit``, outside numbers when a number is not itself longer than that."""
    while _size(text, weight) > limit:
        end, size = 0, 0
        while end < len(text):
            size += _size(text[end], weight)
            if size > limit:
                break
            end += 1
        end = max(end, 1)
        at = end
        while at > 0 and _inside_number(text, at):
            at -= 1
        at = at or end
        yield text[:at]
        text = text[at:]
    if text:
        yield text


def _pieces(text: str, limit: int, weight: int) -> list[str]:
    out: list[str] = []
    for sentence in _SENTENCE.findall(text):
        if not sentence:
            continue
        if _size(sentence, weight) <= limit:
            out.append(sentence)
            continue
        for clause in _CLAUSE.findall(sentence):
            out += _cut(clause, limit, weight)
    return out


def segments(text: str, code: str) -> str:
    """``text`` with a line break (where Kokoro starts a new segment) before each segment would grow too long."""
    limit = _SEGMENT.get(code, _SEGMENT_ESPEAK)
    weight = _DIGIT_WEIGHT.get(code, _DIGIT_WEIGHT_ESPEAK)
    lines, line = [], ""
    for piece in _pieces(text, limit, weight):
        if line and _size(line + piece, weight) > limit:
            lines.append(line)
            line = ""
        line += piece
        if piece.endswith("\n"):
            lines.append(line)
            line = ""
    lines.append(line)
    return "\n".join(x for x in (line.strip() for line in lines) if x)


# the end of a first sentence long enough to be worth its own audio: not after "Dr." or "e.g."
_SENTENCE_END = re.compile(
    r"[。！？]|(?<=[^.\s]{4}[.!?])(?=\s)|(?<=[^.\s]{3}[!?])(?=\s)"
)


# a full stop after one of these ends no sentence (the Realtime sentence feed uses the same list)
ABBREVIATIONS = frozenset(
    "mr mrs ms dr prof sr jr st vs etc e.g i.e fig approx u.s u.k a.m p.m inc ltd co gen col mt".split()  # noqa: SIM905
)


def first_sentence_apart(text: str) -> str:
    """``text`` with a line break (a new segment) after its first sentence, so its audio does not wait for the
    rest."""
    for match in _SENTENCE_END.finditer(text, 6):
        end = match.end()
        word = re.search(r"([A-Za-z.]+)\.$", text[max(0, end - 12) : end])
        if not text[end:].strip():
            break
        if not (word and word[1].lower() in ABBREVIATIONS):
            return text[:end] + "\n" + text[end:].lstrip()
    return text


def set_language(
    gen_kwargs: dict[str, Any], gen_params: Any, voice: str | None, text: str
) -> None:
    """Add this model's own ``lang_code`` (``gen_params``: the signature of its ``generate``) for the request's
    ``language``, and split the text where the model would cut it off."""
    if "lang_code" not in gen_params:
        return
    default = gen_params["lang_code"].default
    code = gen_kwargs.get("lang_code") or lang_code(
        default, voice, text, gen_kwargs.get("language")
    )
    if code is None:
        gen_kwargs.pop("lang_code", None)
        return
    gen_kwargs["lang_code"] = code
    if default == "a" and code not in "ab":
        gen_kwargs["text"] = segments(text, code)
