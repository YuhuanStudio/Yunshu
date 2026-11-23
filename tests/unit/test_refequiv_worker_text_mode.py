"""refequiv on a text-mode (mlx-lm) model: the worker took the tokenizer from ``engine._processor`` (11-23: AttributeError, no text model could be proven)."""

from types import SimpleNamespace

import pytest

from yunshu_verify.refequiv import worker


def test_a_text_mode_engine_has_no_processor_and_gives_its_tokenizer():
    tok = object()
    assert worker.tokenizer_of(SimpleNamespace(_tokenizer=tok)) is tok


def test_a_vlm_engine_gives_its_processor_tokenizer():
    tok = object()
    eng = SimpleNamespace(
        _processor=SimpleNamespace(tokenizer=tok), _tokenizer=object()
    )
    assert worker.tokenizer_of(eng) is tok


def test_an_engine_without_a_tokenizer_is_an_error():
    with pytest.raises(RuntimeError, match="no tokenizer"):
        worker.tokenizer_of(SimpleNamespace(_processor=None))
