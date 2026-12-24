"""Keep stray English words and Simplified characters out of Chinese answers (a user option, off by default).

Qwen4 writes an ordinary English word into Chinese answers on its own (the stock implementation and an 8-bit
checkpoint do too, SPEC-93). When the last visible character of the answer is Chinese and the answer is in plain
prose, a lower-case Latin word token that the prompt never used gets ``penalty`` subtracted from its logit. Names
(capitalised), units after digits, code, math, tool calls, thinking and words the prompt uses are untouched; a
request with a schema or grammar does not get the processor.

The same model also writes Simplified characters into Traditional Chinese answers. For a prompt written in
Traditional Chinese, tokens holding a Simplified-only character (in neither Big5) lose the same amount anywhere in
the answer text, except characters the prompt itself has.

A prompt that mentions Simplified Chinese (not negated) keeps the Simplified part off, one that mentions English
keeps the word part off, and text inside quotation marks or parentheses keeps its words.

The processor reads only the row's token context, so it applies to every row of a speculative window exactly as to
the serial step, and drafting stays on.
"""

from __future__ import annotations

import re
import weakref
from typing import Any

# CJK ideographs, CJK punctuation, full-width forms
_CJK = re.compile(r"[　-〿㐀-䶿一-鿿豈-﫿＀-￯]")
# a token that starts (or is) a lower-case English word; shorter pieces are units and particles
_WORD = re.compile(r"^ ?[a-z]{3,}$")
_WORDS = re.compile(r"[A-Za-z]+")
_TAGS = {
    "<think>": ("think", True),
    "</think>": ("think", False),
    "<tool_call>": ("tool", True),
    "</tool_call>": ("tool", False),
}


def _encodes(ch: str, codec: str) -> bool:
    try:
        ch.encode(codec)
    except UnicodeEncodeError:
        return False
    return True


def simplified_only(ch: str) -> bool:
    """In the mainland character set and in neither Big5: a form Traditional Chinese does not write."""
    return (
        "\u4e00" <= ch <= "\u9fff"
        and _encodes(ch, "gb2312")
        and not _encodes(ch, "cp950")
        and not _encodes(ch, "big5hkscs")
    )


def traditional_only(ch: str) -> bool:
    return (
        "\u4e00" <= ch <= "\u9fff"
        and _encodes(ch, "cp950")
        and not _encodes(ch, "gb2312")
    )


def writes_traditional(text: str) -> bool:
    """The prompt is written in Traditional Chinese (a few such characters, and more of them than Simplified ones)."""
    trad = sum(map(traditional_only, text))
    return trad >= 3 and trad > sum(map(simplified_only, text))


# the prompt asks for (or about) Simplified Chinese, or for English: the matching part of the guard stays off
_ASKS_SIMPLIFIED = re.compile(
    r"简体|簡體|简化字|簡化字|simplified\s+(chinese|characters)|in\s+simplified|zh[-_](cn|hans)",
    re.I,
)
_ASKS_ENGLISH = re.compile(r"英文|英语|英語|english", re.I)
# "不要用簡體" / "no English words" is the opposite request
_NEGATED = re.compile(
    r"(不要|不用|不可|不得|勿|別|别|禁止|避免|而非|不是|not|no|never|avoid|without|instead of)[^，。,.\n]{0,6}$",
    re.I,
)


def asks_for(pattern: re.Pattern, text: str) -> bool:
    """``text`` mentions what ``pattern`` names at least once without a negation just before it."""
    return any(
        not _NEGATED.search(text[max(0, m.start() - 16) : m.start()])
        for m in pattern.finditer(text)
    )


_OPEN = "「『“（("
_CLOSE = "」』”）)"


class Region:
    """Where the text stands: plain Chinese prose, or somewhere the guard must not act."""

    __slots__ = (
        "cjk",
        "fence",
        "inline",
        "math",
        "math_block",
        "quoted",
        "run",
        "think",
        "tick",
        "tool",
    )

    def __init__(self) -> None:
        self.cjk = self.fence = self.inline = self.math = self.math_block = False
        self.think = self.tool = False
        self.quoted = 0  # open quotation marks and parentheses on this line
        self.tick = ""  # the character of the current run of ` or $
        self.run = 0

    def copy(self) -> Region:
        out = Region.__new__(Region)
        for name in Region.__slots__:
            setattr(out, name, getattr(self, name))
        return out

    def _end_run(self) -> None:
        if self.tick == "`":
            if self.run >= 3:
                self.fence = not self.fence
            elif not self.fence and self.run % 2:
                self.inline = not self.inline
        elif self.tick == "$" and not (self.fence or self.inline):
            if self.run >= 2:
                self.math_block = not self.math_block
            else:
                self.math = not self.math
        self.tick, self.run = "", 0

    def feed(self, text: str) -> None:
        tag = _TAGS.get(text)
        if tag is not None:
            self._end_run()
            setattr(self, *tag)
            return
        for ch in text:
            if ch in "`$":
                if self.tick and ch != self.tick:
                    self._end_run()
                self.tick = ch
                self.run += 1
                continue
            if self.tick:
                self._end_run()
            if ch in _OPEN:
                self.quoted += 1
            elif ch in _CLOSE and self.quoted:
                self.quoted -= 1
            if ch == "\n":
                self.inline = self.math = False
                self.quoted = 0
            elif not ch.isspace():
                # a token may hold part of a multi-byte character; those are Chinese far more often than not
                self.cjk = ch == "�" or _CJK.match(ch) is not None

    def text_of_answer(self) -> bool:
        """Plain answer text: outside code, math, tool calls and thinking."""
        return not (
            self.tick
            or self.fence
            or self.inline
            or self.math
            or self.math_block
            or self.think
            or self.tool
        )

    def prose(self) -> bool:
        """Answer text whose last visible character is Chinese, outside quotation marks and parentheses (a quoted
        term or an example asked for stays as the model writes it)."""
        return self.cjk and not self.quoted and self.text_of_answer()


class _Vocabulary:
    """Per tokenizer: the text of each token and the tokens that start an English word."""

    def __init__(self, tokenizer: Any) -> None:
        self._decode = tokenizer.decode
        self._text: dict[int, str] = {}
        self.words: dict[int, str] = {}
        self.simplified: dict[
            int, frozenset[str]
        ] = {}  # tokens holding a Simplified-only character
        for i in sorted(tokenizer.get_vocab().values()):
            piece = self.text(i)
            if _WORD.match(piece):
                self.words[i] = piece.lstrip(" ")
            elif found := frozenset(filter(simplified_only, piece)):
                self.simplified[i] = found

    def text(self, token: int) -> str:
        got = self._text.get(token)
        if got is None:
            got = self._text[token] = self._decode([token], skip_special_tokens=False)
        return got


_vocabularies: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def vocabulary(tokenizer: Any) -> _Vocabulary:
    found = _vocabularies.get(tokenizer)
    if found is None:
        found = _vocabularies[tokenizer] = _Vocabulary(tokenizer)
    return found


class ChineseEnglishGuard:
    """One request's processor (the round driver's ``windowed_history`` protocol)."""

    windowed_history = True

    def __init__(self, tokenizer: Any, prompt_ids: Any, penalty: float) -> None:
        self.penalty = float(penalty)
        self.vocab = vocabulary(tokenizer)
        prompt = [int(t) for t in prompt_ids]
        self.start = len(prompt)
        text = tokenizer.decode(prompt)
        used: set[str] = set()
        for word in _WORDS.findall(text.lower()):
            used.update(word[:n] for n in range(3, len(word) + 1))
        self.banned = (
            []
            if asks_for(_ASKS_ENGLISH, text)
            else [i for i, w in self.vocab.words.items() if w not in used]
        )
        # Simplified characters are lowered for a Traditional Chinese request, except those the prompt itself has
        quoted = set(text)
        self.foreign = (
            [i for i, chars in self.vocab.simplified.items() if not chars <= quoted]
            if writes_traditional(text) and not asks_for(_ASKS_SIMPLIFIED, text)
            else []
        )
        self._index: dict[str, Any] = {}
        self._seen = self.start
        self.region = Region()
        # a prompt that ends inside <think> (the generation prompt opened it) starts the answer in thinking
        for token in reversed(prompt[-64:]):
            piece = self.vocab.text(token)
            if piece in ("<think>", "</think>"):
                self.region.think = piece == "<think>"
                break

    def state(self, context: list[int], extra: Any = ()) -> Region:
        """The region after the row's committed ``context`` (kept incrementally) and ``extra`` tokens of a
        window that are not committed (never kept)."""
        for token in context[self._seen :]:
            self.region.feed(self.vocab.text(token))
        self._seen = max(self._seen, len(context))
        if not len(extra):
            return self.region
        out = self.region.copy()
        for token in extra:
            out.feed(self.vocab.text(int(token)))
        return out

    def follow_context(self, context: list[int], logits: Any, extra: Any = ()) -> Any:
        region = self.state(context, extra)
        groups = []
        if region.prose():
            groups.append(("banned", self.banned))
        if self.foreign and region.text_of_answer():
            groups.append(("foreign", self.foreign))
        for name, ids in groups:
            if not ids:
                continue
            index = self._index.get(name)
            if index is None:
                import mlx.core as mx

                vocab = int(logits.shape[-1])
                index = self._index[name] = mx.array(
                    [i for i in ids if i < vocab], dtype=mx.uint32
                )
            logits = logits.at[..., index].add(-self.penalty)
        return logits

    def __call__(self, tokens: Any, logits: Any) -> Any:
        return self.follow_context([int(t) for t in tokens.tolist()], logits)
