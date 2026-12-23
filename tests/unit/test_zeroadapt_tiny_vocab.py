"""B-107: a census tiny's token tables hold every id its tokenizer can hand them."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx_vlm")

from tests.support import zeroadapt_census as census  # noqa: E402


@pytest.mark.parametrize("model_type", ["gemma4_text", "gemma3n"])
def test_every_table_the_token_ids_index_is_as_wide_as_the_vocabulary(model_type):
    _cls, cfg = census.tiny_vlm_config(model_type)
    widths = {
        key: value
        for scope in (cfg, cfg.get("text_config") or {})
        for key, value in scope.items()
        if key.startswith("vocab_size") and isinstance(value, int)
    }
    assert widths and set(widths.values()) == {census.VOCAB}, widths
