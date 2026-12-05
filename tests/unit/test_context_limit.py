"""One context-window resolver: every spelling the four old resolvers knew, plus the ones they missed."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine import context_limit as cl


def test_inkling_spelling_is_found_in_the_text_config():
    cfg = {
        "model_type": "inkling2_loop",
        "text_config": {"model_max_length": 1048576},
        "mtp_config": {"max_position_embeddings": 4096},
    }
    assert cl.from_config(cfg) == (1048576, "text_config.model_max_length")


def test_a_draft_or_vision_head_never_answers():
    cfg = {
        "vision_config": {"max_position_embeddings": 577},
        "mtp_config": {"max_position_embeddings": 4096},
    }
    assert cl.from_config(cfg) is None


def test_old_keys_and_nesting_still_resolve():
    assert cl.from_config({"max_seq_len": 8192}) == (8192, "max_seq_len")
    assert cl.from_config(
        {"thinker_config": {"text_config": {"context_length": 65536}}}
    ) == (
        65536,
        "thinker_config.text_config.context_length",
    )
    assert cl.from_config({"llm_config": {"max_context": 32768}}) == (
        32768,
        "llm_config.max_context",
    )


def test_the_text_part_beats_a_wrapper_default():
    cfg = {
        "max_position_embeddings": 2048,
        "text_config": {"max_position_embeddings": 131072},
    }
    assert cl.from_config(cfg) == (131072, "text_config.max_position_embeddings")


def test_model_beats_config_beats_tokenizer():
    tok = SimpleNamespace(model_max_length=131072)
    model = SimpleNamespace(args=SimpleNamespace(max_position_embeddings=32768))
    cfg = {"max_position_embeddings": 40960}
    assert cl.resolve(model=model, config=cfg, tokenizer=tok) == (
        32768,
        "model.args.max_position_embeddings",
    )
    assert cl.resolve(config=cfg, tokenizer=tok) == (40960, "max_position_embeddings")
    assert cl.resolve(tokenizer=tok) == (131072, "tokenizer.model_max_length")


def test_the_tokenizer_is_untrusted_for_the_guard_and_ignores_the_sentinel():
    assert (
        cl.resolve(
            tokenizer=SimpleNamespace(model_max_length=1048576), trusted_only=True
        )
        is None
    )
    assert cl.resolve(tokenizer=SimpleNamespace(model_max_length=int(1e30))) is None
    assert cl.resolve() is None
