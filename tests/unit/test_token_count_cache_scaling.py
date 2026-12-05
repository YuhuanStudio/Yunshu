"""A long session's history is counted from the cache on the next request: no message is tokenized twice."""

import pytest

from yunshu_engine.tokens import TokenCountCache, count_message_tokens


class _Tok:
    def __init__(self):
        self.calls = 0

    def encode(self, text):
        self.calls += 1
        return list(range(len(text) // 4 + 1))


@pytest.mark.parametrize("n", [100, 400, 1600])
def test_second_pass_over_the_history_does_not_tokenize(n):
    tok, cache = _Tok(), TokenCountCache()
    messages = [
        {
            "role": "user" if i % 2 else "assistant",
            "content": f"message {i} " + "x" * 1500,
        }
        for i in range(n)
    ]
    first = count_message_tokens(messages, tok, text_counter=cache.count)
    assert tok.calls == n
    tok.calls = 0
    for _ in range(3):  # the next three turns resend the same history
        assert count_message_tokens(messages, tok, text_counter=cache.count) == first
    # old: 128 entries < n messages, so every pass missed every message
    assert tok.calls == 0
