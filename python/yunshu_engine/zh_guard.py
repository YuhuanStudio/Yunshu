"""Keep stray English words out of Chinese prose (a user option, off by default).

Qwen4 writes an ordinary English word into Chinese answers on its own (the stock implementation and an 8-bit
checkpoint do too, SPEC-93). When the last visible character of the answer is Chinese and the answer is in plain
prose, a lower-case Latin word token that the prompt never used gets ``penalty`` subtracted from its logit. Names
(capitalised), units after digits, code, math, tool calls, thinking and words the prompt uses are untouched; a
request with a schema or grammar does not get the processor.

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


class Region:
    """Where the text stands: plain Chinese prose, or somewhere the guard must not act."""

    __slots__ = (
        "cjk",
        "fence",
        "inline",
        "math",
        "math_block",
        "run",
        "think",
        "tool",
        "tick",
    )

    def __init__(self) -> None:
        self.cjk = self.fence = self.inline = self.math = self.math_block = False
        self.think = self.tool = False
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
            if ch == "\n":
                self.inline = self.math = False
            elif not ch.isspace():
                # a token may hold part of a multi-byte character; those are Chinese far more often than not
                self.cjk = ch == "�" or _CJK.match(ch) is not None

    def prose(self) -> bool:
        return self.cjk and not (
            self.tick
            or self.fence
            or self.inline
            or self.math
            or self.math_block
            or self.think
            or self.tool
        )


class _Vocabulary:
    """Per tokenizer: the text of each token and the tokens that start an English word."""

    def __init__(self, tokenizer: Any) -> None:
        self._decode = tokenizer.decode
        self._text: dict[int, str] = {}
        self.words: dict[int, str] = {}
        for i in sorted(tokenizer.get_vocab().values()):
            piece = self.text(i)
            if _WORD.match(piece):
                self.words[i] = piece.lstrip(" ")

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
        used: set[str] = set()
        for word in _WORDS.findall(tokenizer.decode(prompt).lower()):
            used.update(word[:n] for n in range(3, len(word) + 1))
        self.banned = [i for i, w in self.vocab.words.items() if w not in used]
        self._index: Any = None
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
        if not self.state(context, extra).prose() or not self.banned:
            return logits
        import mlx.core as mx

        if self._index is None:
            vocab = int(logits.shape[-1])
            self._index = mx.array(
                [i for i in self.banned if i < vocab], dtype=mx.uint32
            )
        return logits.at[..., self._index].add(-self.penalty)

    def __call__(self, tokens: Any, logits: Any) -> Any:
        return self.follow_context([int(t) for t in tokens.tolist()], logits)
