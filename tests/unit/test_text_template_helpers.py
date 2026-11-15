"""History normalisation and the double-BOS guard that every text render goes through."""

from yunshu_engine.text_utils import close_dangling_think, encode_raw_prompt


def test_closes_dangling_think_before_tool_call():
    msgs = [
        {"role": "assistant", "content": "<think>plan <tool_call>x</tool_call>"},
        {"role": "assistant", "content": "<think>a</think>b <tool_call>x</tool_call>"},
        {"role": "user", "content": "<think><tool_call>"},
    ]
    out = close_dangling_think(msgs)
    assert out[0]["content"] == "<think>plan </think><tool_call>x</tool_call>"
    assert out[1]["content"] == msgs[1]["content"]  # already closed
    assert out[2] is msgs[2]  # non-assistant untouched
    assert msgs[0]["content"] == "<think>plan <tool_call>x</tool_call>"  # not mutated


class _Tok:
    def __init__(self, bos=None, accept_kwarg=True):
        self.bos_token = bos
        self.accept_kwarg = accept_kwarg
        self.calls = []

    def encode(self, text, **kwargs):
        if kwargs and not self.accept_kwarg:
            raise TypeError("no kwargs")
        self.calls.append(kwargs)
        return [1, 2, 3]


def test_encode_skips_special_tokens_when_text_already_has_bos():
    tok = _Tok(bos="<s>")
    assert encode_raw_prompt(tok, "<s>hello") == [1, 2, 3]
    assert tok.calls[-1] == {"add_special_tokens": False}
    encode_raw_prompt(tok, "hello")
    assert tok.calls[-1] == {"add_special_tokens": True}


def test_encode_falls_back_when_kwarg_is_unsupported():
    tok = _Tok(bos="<s>", accept_kwarg=False)
    assert encode_raw_prompt(tok, "hello") == [1, 2, 3]
    assert tok.calls == [{}]
