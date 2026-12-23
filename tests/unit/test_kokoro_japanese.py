"""Kokoro reads Japanese without pyopenjtalk and mojimoji, which have no wheels (B-498)."""

from __future__ import annotations

import sys

import pytest

from yunshu_engine import kokoro_ja


def test_a_missing_dictionary_is_named(monkeypatch):
    monkeypatch.setattr(kokoro_ja, "_absent", lambda name: name != "fugashi")
    with pytest.raises(ImportError, match="jaconv, unidic-lite"):
        kokoro_ja.ensure_japanese_reader()


def test_japanese_text_gets_japanese_sounds_and_numbers():
    for name in ("fugashi", "jaconv", "unidic_lite", "misaki"):
        pytest.importorskip(name)
    kokoro_ja.ensure_japanese_reader()
    from misaki import ja

    read = ja.JAG2P()
    assert read("こんにちは")[0].startswith("koɲɲiʨi")
    # 333 is read as one number, not three digits
    assert "bʲijakɯ" in read("333メートル")[0].replace(" ", "")
    assert "pyopenjtalk" in sys.modules
