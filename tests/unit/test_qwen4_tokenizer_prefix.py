"""A Qwen4 prompt reuses the tokens of the previous turn up to its last <|im_end|> (it re-encoded 170K+ tokens every turn)."""

import pytest

pytest.importorskip("transformers")
from mlx_lm.tokenizer_utils import TokenizerWrapper  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from tests.unit.test_qwen4_tokenizer_compat import tiny_ranks  # noqa: E402
from yunshu_engine.arch.qwen4 import tokenizer_compat as tc  # noqa: E402
from yunshu_engine.tokenizer_prefix import TokenizerPrefixCache  # noqa: E402


@pytest.fixture
def tokenizer(tmp_path):
    ranks = tiny_ranks()
    base = len(ranks)
    config = {
        "added_tokens_decoder": {
            str(base + i): {"content": name, "special": True, "normalized": False}
            for i, name in enumerate(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
        }
    }
    specials = tc.special_tokens(config, base)
    (tmp_path / "tokenizer.json").write_text(tc.build_tokenizer_json(ranks, specials))
    return TokenizerWrapper(
        PreTrainedTokenizerFast(
            tokenizer_file=str(tmp_path / "tokenizer.json"),
            eos_token="<|im_end|>",
            pad_token="<|endoftext|>",
        )
    )


TURNS = [
    "<|im_start|>system\nthe hello in the ing<|im_end|>\n",
    "<|im_start|>user\n你好 hello é \n\n  the<|im_end|>\n",
    "<|im_start|>assistant\nlo ll llo\n<|im_end|>\n<|im_start|>user\nthe 🏳️‍🌈 hello<|im_end|>\n<|im_start|>assistant\n",
]


def test_qwen4_tokenizer_is_certified_for_fence_reuse_and_exact(tokenizer):
    cache = TokenizerPrefixCache()
    assert cache.qualify(tokenizer) is not None
    text = ""
    for turn in TURNS:
        text += turn
        assert cache.encode(
            tokenizer, text, add_special_tokens=False
        ) == tokenizer.encode(text, add_special_tokens=False)
    assert cache.hits == len(TURNS) - 1 and cache.reused_tokens > 0


def _full_reach(tokenizer, text):
    import itertools

    enc = tokenizer._tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True
    )
    return list(
        itertools.accumulate((max(a, b) for a, b in enc["offset_mapping"]), max)
    )


def test_reach_encodes_only_the_new_tail_and_equals_the_full_offsets(
    tokenizer, monkeypatch
):
    cache = TokenizerPrefixCache()
    raw = tokenizer._tokenizer
    seen = []
    original = type(raw).__call__

    def spy(self, text, **kw):
        seen.append(len(text))
        return original(self, text, **kw)

    monkeypatch.setattr(type(raw), "__call__", spy)
    text = ""
    for turn in TURNS:
        text += turn
        ids = cache.encode(tokenizer, text, add_special_tokens=False)
        seen.clear()
        got = cache.reach(tokenizer, text, ids)
        encoded = list(seen)
        assert list(got) == _full_reach(tokenizer, text)
    # the last turn re-encoded its own text only, not the whole prompt
    assert encoded and encoded[-1] < len(text) - len(TURNS[0])
