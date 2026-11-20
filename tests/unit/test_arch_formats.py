"""arch.formats registry: table / hints / match read a kind module's TABLE and HINTS."""

from __future__ import annotations

import importlib.util
import re
import sys

import pytest

from yunshu_engine.arch import formats


@pytest.fixture
def fake_kind(tmp_path, monkeypatch):
    path = tmp_path / "fake.py"
    path.write_text('import re\nTABLE = {"a": 1}\nHINTS = [(re.compile("x"), "a")]\n')
    spec = importlib.util.spec_from_file_location(
        "yunshu_engine.arch.formats.fake", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "yunshu_engine.arch.formats.fake", module)
    return module


def test_table_reads_kind_table(fake_kind):
    assert formats.table("fake") == {"a": 1}


def test_hints_reads_kind_hints(fake_kind):
    hints = formats.hints("fake")
    assert len(hints) == 1
    assert hints[0][0].pattern == "x"
    assert hints[0][1] == "a"


def test_match_hit(fake_kind):
    assert formats.match("fake", "model-x-7b") == "a"


def test_match_miss_returns_default(fake_kind):
    assert formats.match("fake", "llama") is None
    assert formats.match("fake", "llama", default="d") == "d"


def test_match_none_name_returns_default(fake_kind):
    assert formats.match("fake", None) is None
    assert formats.match("fake", "", default="d") == "d"


def test_match_is_first_hint_wins(fake_kind, monkeypatch):
    module = sys.modules["yunshu_engine.arch.formats.fake"]
    module.HINTS = [(re.compile("x"), "first"), (re.compile("x"), "second")]
    assert formats.match("fake", "x") == "first"
