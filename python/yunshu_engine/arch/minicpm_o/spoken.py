"""The words the speech head of MiniCPM-o 5.5 is given for a reply.

The head learned to read Simplified characters: eight replies in Traditional Chinese, read back by a recogniser, had 45 % of
their characters wrong, and 2 % with the same replies respelled (12-30). So the head hears Simplified words, and the reply a
person sees stays as the model wrote it. The text model does not run again for them: a respelled word takes the hidden state
of the written word at the same place, which reads back as well as a second pass over the new words (2.0 % against 2.3 %).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

DATA = Path(__file__).parents[2] / "data" / "zh_simplified.txt"


@cache
def _table() -> dict[int, str]:
    pairs = DATA.read_text(encoding="utf-8").split()
    return {ord(p[0]): p[1] for p in pairs}


def simplified(text: str) -> str:
    """``text`` in Simplified characters, one for one: a place in it is the same place in the original."""
    return text.translate(_table())


def _ends(tokenizer: Any, ids: list[int]) -> list[int]:
    """How many characters are complete after each token (a token may hold a part of a character)."""
    return [len(tokenizer.decode(ids[: k + 1]).rstrip("�")) for k in range(len(ids))]


def respell(tokenizer: Any, ids: list[int]) -> tuple[list[int], list[int]]:
    """The tokens to speak for the written ``ids`` (a clause or a whole reply), and for each the place in ``ids`` whose hidden
    state belongs to it."""
    written = tokenizer.decode(ids)
    words = simplified(written)
    if words == written:
        return list(ids), list(range(len(ids)))
    spoken = tokenizer.encode(words, add_special_tokens=False)
    have = _ends(tokenizer, ids)
    places, k = [], 0
    for end in _ends(tokenizer, spoken):
        while k < len(have) - 1 and have[k] < end:
            k += 1
        places.append(k)
    return spoken, places
