"""A character split across tokens never surfaces broken (B-140): every streaming detokenizer class the serving paths
use, a byte per token, a stop string in Chinese, and a reply cut inside a character."""

import pytest

tu = pytest.importorskip("mlx_lm.tokenizer_utils")

from yunshu_engine.text_utils import (  # noqa: E402
    StopHoldbackBuffer,
    detok_segment,
    final_segment,
)

TEXT = "天气好。臺灣的資訊 龘𠮷 ok 😀 END"


class ByteTokens:
    """One token per byte: the most a character can be split."""

    def __init__(self, kind):
        self.kind = kind

    def __len__(self):
        return 256

    def convert_ids_to_tokens(self, ids):
        if self.kind == "spm":  # byte fallback tokens
            return [f"<0x{i:02X}>" for i in ids]
        by_byte = {b: c for c, b in tu._byte_decoder().items()}
        return [by_byte[i] for i in ids]

    def decode(self, ids, **kw):
        return bytes(ids).decode("utf-8", "replace")

    def encode(self, text, **kw):
        return list(text.encode())


def _detok(kind):
    tok = ByteTokens(kind)
    cls = {
        "bpe": tu.BPEStreamingDetokenizer,
        "spm": tu.SPMStreamingDetokenizer,
        "naive": tu.NaiveStreamingDetokenizer,
    }[kind]
    return cls(tok)


def _stream(detok, ids, stop=None):
    held, out = StopHoldbackBuffer([stop] if stop else []), []
    for t in ids:
        out.append(held.feed(detok_segment(detok, t)))
        if held.contains_stop():
            return "".join(out) + held.take_stopped()
    out.append(held.feed(final_segment(detok)) + held.flush())
    return "".join(out)


@pytest.mark.parametrize("kind", ["bpe", "spm", "naive"])
def test_split_characters_are_rebuilt(kind):
    assert _stream(_detok(kind), list(TEXT.encode())) == TEXT


@pytest.mark.parametrize("kind", ["bpe", "spm", "naive"])
def test_a_reply_cut_inside_a_character_ends_before_it(kind):
    data = "好的。天气".encode()
    assert _stream(_detok(kind), list(data[:-1])) == "好的。天"


@pytest.mark.parametrize("kind", ["bpe", "spm", "naive"])
def test_a_chinese_stop_string_split_into_bytes_cuts_exactly(kind):
    assert _stream(_detok(kind), list(TEXT.encode()), stop="資訊") == "天气好。臺灣的"
