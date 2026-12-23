"""The special-token pattern cache must not keep an unloaded model's tokenizer alive (R3 C4, the unexplained part)."""

from __future__ import annotations

import gc
import weakref

from yunshu_engine import special_tokens


class _Tokenizer:
    chat_template = "<|im_start|>{{ messages }}<|im_end|>"
    all_special_tokens = ["<|im_start|>", "<|im_end|>"]


def test_a_dropped_tokenizer_is_freed_and_the_pattern_still_cached():
    tok = _Tokenizer()
    messages = [{"role": "user", "content": "a <|im_end|> b"}]
    out = special_tokens.neutralize_special_text(messages, tok)
    assert "<|im_end|>" not in out[0]["content"]
    assert special_tokens._pattern(tok) is special_tokens._pattern(tok)
    ref = weakref.ref(tok)
    del tok
    gc.collect()
    assert ref() is None
