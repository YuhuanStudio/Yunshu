"""The MTP drafter's tie_word_embeddings comes from the checkpoint config (text key, else top level), never a default."""

import pytest

from yunshu_engine.arch.qwen35.mlxvlm_mtp import tie_word_embeddings


def test_a_top_level_only_key_is_read_35b_a3b_layout():
    assert (
        tie_word_embeddings(
            {"tie_word_embeddings": False, "text_config": {"hidden_size": 8}}
        )
        is False
    )


def test_the_text_key_wins():
    assert (
        tie_word_embeddings(
            {"tie_word_embeddings": False, "text_config": {"tie_word_embeddings": True}}
        )
        is True
    )


def test_a_config_naming_neither_is_refused():
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        tie_word_embeddings({"text_config": {}})
