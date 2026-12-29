"""The tokenizer built from tiktoken.model reproduces tiktoken's byte-pair merges (a reference BPE written here)."""

import base64
import json

import pytest
import regex

from yunshu_engine.arch.qwen4 import tokenizer_compat as tc

WORDS = [
    b"th",
    b"he",
    b"the",
    b" t",
    b" th",
    b" the",
    b"in",
    b"ing",
    b"er",
    b"\xe4\xbd",
    b"\xe4\xbd\xa0",
    b"lo",
    b"ll",
    b"llo",
    b"hello",
    b" hello",
]


def tiny_ranks() -> dict[bytes, int]:
    ranks = {bytes([i]): i for i in range(256)}
    for i, w in enumerate(WORDS):
        ranks[w] = 256 + i
    return ranks


def reference_bpe(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    """tiktoken's algorithm: merge the adjacent pair whose concatenation has the lowest rank, until none is a token."""
    parts = [bytes([b]) for b in piece]
    while len(parts) > 1:
        pairs = [
            (ranks[parts[i] + parts[i + 1]], i)
            for i in range(len(parts) - 1)
            if parts[i] + parts[i + 1] in ranks
        ]
        if not pairs:
            break
        _, i = min(pairs)
        parts[i : i + 2] = [parts[i] + parts[i + 1]]
    return [ranks[p] for p in parts]


def reference_encode(text: str, ranks) -> list[int]:
    out: list[int] = []
    for m in regex.finditer(tc.SPLIT_PATTERN, text):
        out += reference_bpe(m.group().encode(), ranks)
    return out


def build(ranks):
    from tokenizers import Tokenizer

    specials = {
        f"<|reserved_token_{i}|>": len(ranks) + i for i in range(tc.NUM_RESERVED)
    }
    specials["<|im_end|>"] = specials.pop(f"<|reserved_token_{2}|>")
    return Tokenizer.from_str(tc.build_tokenizer_json(ranks, specials)), specials


@pytest.mark.parametrize(
    "text",
    [
        "the hello there",
        "  the   in thing\n\nhello hello",
        "你好 the ing\tthe",
        "It's the lloyd's 12345 hello_world()",
        "",
    ],
)
def test_encode_matches_the_reference_bpe(text):
    ranks = tiny_ranks()
    tok, _ = build(ranks)
    assert tok.encode(text, add_special_tokens=False).ids == reference_encode(
        text, ranks
    )
    assert tok.decode(tok.encode(text, add_special_tokens=False).ids) == text


def test_special_tokens_are_added_after_the_base_vocabulary():
    ranks = tiny_ranks()
    tok, specials = build(ranks)
    end = specials["<|im_end|>"]
    assert end >= len(ranks)
    assert tok.encode("a<|im_end|>", add_special_tokens=False).ids[-1] == end
    # the chat encoder's data segments: a control string is plain text there
    tok.encode_special_tokens = True
    assert end not in tok.encode("a<|im_end|>", add_special_tokens=False).ids


def test_special_names_come_from_added_tokens_decoder():
    cfg = {"added_tokens_decoder": {"300": {"content": "<|im_start|>"}}}
    sp = tc.special_tokens(cfg, 300)
    assert sp["<|im_start|>"] == 300 and sp["<|reserved_token_301|>"] == 301
    assert len(sp) == tc.NUM_RESERVED


def test_tokenizer_dir_prefers_the_checkpoint_files(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}")
    assert tc.ensure_tokenizer_dir(tmp_path) == tmp_path
    (tmp_path / "tokenizer.json").unlink()
    (tmp_path / "tokenizer-compat").mkdir()
    (tmp_path / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    assert tc.ensure_tokenizer_dir(tmp_path) == tmp_path / "tokenizer-compat"


def test_tokenizer_dir_builds_from_tiktoken_model_once(tmp_path):
    ranks = tiny_ranks()
    (tmp_path / "tiktoken.model").write_text(
        "\n".join(f"{base64.b64encode(t).decode()} {r}" for t, r in ranks.items())
        + "\n"
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "auto_map": {"AutoTokenizer": ["x", None]},
                "tokenizer_class": "Qwen4Tokenizer",
                "chat_template": "t",
                "added_tokens_decoder": {str(len(ranks)): {"content": "<|im_start|>"}},
            }
        )
    )
    cache = tmp_path / "cache"
    out = tc.ensure_tokenizer_dir(tmp_path, cache)
    assert out.parent == cache and (out / "tokenizer.json").is_file()
    cfg = json.loads((out / "tokenizer_config.json").read_text())
    assert (
        cfg["tokenizer_class"] == "PreTrainedTokenizerFast"
        and "auto_map" not in cfg
        and "chat_template" not in cfg
    )
    stamp = (out / "tokenizer.json").stat().st_mtime_ns
    assert tc.ensure_tokenizer_dir(tmp_path, cache) == out
    assert (out / "tokenizer.json").stat().st_mtime_ns == stamp
    assert tc.load_ranks(tmp_path / "tiktoken.model") == ranks


def test_missing_vocabulary_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="tiktoken.model"):
        tc.ensure_tokenizer_dir(tmp_path)


def test_hooks_hand_the_loader_a_plain_tokenizer_dir(tmp_path, monkeypatch):
    from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks

    monkeypatch.setattr("yunshu_engine.paths.home", lambda: tmp_path / "home")
    model = tmp_path / "m"
    model.mkdir()
    hooks = Qwen4Hooks()
    # nothing to build from: the loader reports its own error
    assert hooks.tokenizer_dir(model) == model
    ranks = tiny_ranks()
    (model / "tiktoken.model").write_text(
        "\n".join(f"{base64.b64encode(t).decode()} {r}" for t, r in ranks.items())
        + "\n"
    )
    out = hooks.tokenizer_dir(model)
    assert out != model and (out / "tokenizer.json").is_file()
    (model / "tokenizer.json").write_text("{}")
    assert hooks.tokenizer_dir(model) == model  # a shipped tokenizer.json wins


def _checkpoint(tmp_path):
    model = tmp_path / "m"
    model.mkdir()
    ranks = tiny_ranks()
    (model / "tiktoken.model").write_text(
        "\n".join(f"{base64.b64encode(t).decode()} {r}" for t, r in ranks.items())
        + "\n"
    )
    (model / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "auto_map": {"AutoTokenizer": ["x", None]},
                "tokenizer_class": "Qwen4Tokenizer",
            }
        )
    )
    (model / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "patch_size": 16,
                "auto_map": {"AutoProcessor": "p.Q"},
                "processor_class": "Qwen4VLProcessor",
            }
        )
    )
    return model


def test_frontend_dir_serves_tokenizer_and_processor_without_remote_code(tmp_path):
    model = _checkpoint(tmp_path)
    loader_cfg = {
        "model_type": "qwen4_exp",
        "vision_config": {"model_type": "qwen4_exp_vision"},
    }
    cache = tmp_path / "cache"
    out = tc.ensure_frontend_dir(model, loader_cfg, cache)
    assert json.loads((out / "config.json").read_text()) == loader_cfg
    assert json.loads((out / "preprocessor_config.json").read_text()) == {
        "patch_size": 16
    }
    assert (
        json.loads((out / "tokenizer_config.json").read_text())["tokenizer_class"]
        == "PreTrainedTokenizerFast"
    )
    assert (out / "tokenizer.json").exists() and (
        out / "processor_config.json"
    ).read_text() == "{}"
    stamp = (out / "config.json").stat().st_mtime_ns
    assert tc.ensure_frontend_dir(model, loader_cfg, cache) == out
    assert (out / "config.json").stat().st_mtime_ns == stamp
    other = tc.ensure_frontend_dir(model, {**loader_cfg, "x": 1}, cache)
    assert other != out  # another loader view is another directory


@pytest.mark.parametrize("prefetch", [False, True])
def test_hooks_build_the_frontend_dir_for_the_release_only(
    tmp_path, monkeypatch, prefetch
):
    from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks

    monkeypatch.setattr("yunshu_engine.paths.home", lambda: tmp_path / "home")
    model = _checkpoint(tmp_path)
    hooks = Qwen4Hooks()
    config = {
        "model_type": "qwen4_moe",
        "text_config": {"model_type": "qwen4_moe_text"},
    }
    if not prefetch:
        hooks.before_load(config)
    out = (
        hooks.tokenizer_dir(model, config=config)
        if prefetch
        else hooks.tokenizer_dir(model)
    )
    assert json.loads((out / "config.json").read_text())["model_type"] == "qwen4_exp"
    preview = Qwen4Hooks()
    preview.before_load({"model_type": "qwen4_exp"})
    (model / "tokenizer.json").write_text("{}")
    assert preview.tokenizer_dir(model) == model
