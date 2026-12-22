"""The llguidance token tables (about a second of vocabulary walking) are built in the
background at model load, once per mask width, without blocking the caller."""

import threading
import time
from unittest.mock import patch

import pytest

from yunshu_engine import settings
from yunshu_engine import tool_call_grammar as tcg

pytest.importorskip("llguidance")


class _Hf:
    """Stands in for a Hugging Face tokenizer (has ``backend_tokenizer``)."""

    backend_tokenizer = object()

    def __len__(self):
        return 1000


class _Engine:
    def __init__(self, tok, config=None):
        self._tokenizer = tok
        self._config = config or {}
        self._model = None


class _Builds(list):
    """Widths built so far; ``gate`` holds a build open until the test sets it (set by default)."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()
        self.gate.set()


@pytest.fixture
def slow_build():
    calls = _Builds()
    before = set(tcg._TOKENIZERS) | set(tcg._TOKENIZER_BYTES) | set(tcg._BUILD_LOCKS)

    def fake_from_tokenizer(hf, n_vocab):
        calls.append(n_vocab)
        assert calls.gate.wait(10)
        return ("llt", n_vocab)

    with patch("llguidance.hf.from_tokenizer", fake_from_tokenizer):
        yield calls
    # every entry the test added goes, whatever its width (keys carry id(tokenizer): a recycled id must miss)
    for cache in (tcg._TOKENIZERS, tcg._TOKENIZER_BYTES, tcg._BUILD_LOCKS):
        for key in [k for k in cache if k not in before]:
            cache.pop(key, None)


def _wait_cached(tok, width, timeout=5.0):
    key = (id(tcg._hf_tokenizer(tok)), width)
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if key in tcg._TOKENIZERS:
            return True
        time.sleep(0.01)
    return False


def test_prewarm_returns_at_once_and_builds_only_the_tokenizer_width(
    slow_build, monkeypatch
):
    from yunshu_engine import engagement

    done = threading.Event()
    real_count = engagement.count
    monkeypatch.setattr(
        engagement,
        "count",
        lambda name, n=1: (
            (done.set() if name == "grammar_prewarm" else None) or real_count(name, n)
        ),
    )
    tok = _Hf()
    slow_build.gate.clear()  # the build stays open until released below
    assert tcg.prewarm_for_engine(_Engine(tok, {"vocab_size": 1024})) is True
    # prewarm returned while the build is still held open: nothing waits for it
    assert (id(tcg._hf_tokenizer(tok)), 1000) not in tcg._TOKENIZERS
    slow_build.gate.set()
    assert _wait_cached(tok, 1000)
    assert done.wait(5)  # the prewarm task finished: it built the one table and stopped
    assert slow_build == [1000]  # was [1000, 1024]: two ~0.45 GiB tables at every load
    # a later request finds the cached table: no further build
    assert tcg.llg_tokenizer(tok, 1000) == ("llt", 1000)
    assert slow_build == [1000]
    # the forced-tool width is built on first use, once
    assert tcg.llg_tokenizer(tok, 1024) == ("llt", 1024)
    assert tcg.llg_tokenizer(tok, 1024) == ("llt", 1024)
    assert sorted(slow_build) == [1000, 1024]


def test_a_request_during_the_prewarm_waits_for_it_instead_of_building_again(
    slow_build,
):
    tok = _Hf()
    slow_build.gate.clear()
    assert tcg.prewarm_llg_tokenizer(tok) is True
    end = time.monotonic() + 30
    # prewarm is inside from_tokenizer now
    while not slow_build and time.monotonic() < end:
        time.sleep(0.005)
    assert slow_build
    got = []
    t = threading.Thread(target=lambda: got.append(tcg.llg_tokenizer(tok, 1000)))
    t.start()
    slow_build.gate.set()
    t.join(5)
    assert got == [("llt", 1000)]
    assert slow_build == [1000]


def test_skipped_without_a_hf_tokenizer_llguidance_or_when_disabled(
    slow_build, monkeypatch
):
    class NoHf:
        def __len__(self):
            return 1000

    assert tcg.prewarm_llg_tokenizer(NoHf()) is False
    assert tcg.prewarm_llg_tokenizer(None) is False
    with patch("importlib.util.find_spec", return_value=None):
        assert tcg.prewarm_llg_tokenizer(_Hf()) is False
    monkeypatch.setenv("YUNSHU_GRAMMAR_PREWARM", "0")
    assert settings.get("YUNSHU_GRAMMAR_PREWARM") is False
    assert tcg.prewarm_llg_tokenizer(_Hf()) is False
    assert slow_build == []


def test_a_failing_build_is_swallowed(slow_build):
    with patch.object(tcg, "llg_tokenizer", side_effect=RuntimeError("boom")):
        tok = _Hf()
        assert tcg.prewarm_llg_tokenizer(tok) is True
        time.sleep(0.2)  # the worker logs and moves on; later requests build normally
    assert tcg.llg_tokenizer(tok, 1000) == ("llt", 1000)


class _Backend:
    def __init__(self, text):
        self.text = text

    def to_str(self):
        return self.text


class _Tok:
    """A reload's tokenizer: a new object with the same content."""

    eos_token_id = 1

    def __init__(self, text):
        self.backend_tokenizer = _Backend(text)

    def __len__(self):
        return 1000


def test_a_reloaded_tokenizer_reuses_its_table(slow_build):
    first = tcg.llg_tokenizer(_Tok("vocabulary A"), 1000)
    assert tcg.llg_tokenizer(_Tok("vocabulary A"), 1000) is first
    assert slow_build == [1000]
    tcg.llg_tokenizer(_Tok("vocabulary B"), 1000)
    assert slow_build == [1000, 1000]


def test_the_tables_are_bounded_and_take_their_matchers_with_them(
    slow_build, monkeypatch
):
    from yunshu_engine.grammar_compile import ARTIFACTS

    monkeypatch.setattr(tcg, "_TOKENIZERS", {})
    monkeypatch.setattr(tcg, "_TOKENIZER_BYTES", {})
    oldest = tcg.llg_tokenizer(_Tok("v0"), 1000)
    ARTIFACTS.get(("matcher", id(oldest), "g"), lambda: (oldest, None, None))
    for i in range(1, tcg.MAX_TOKEN_TABLES + 1):
        tcg.llg_tokenizer(_Tok(f"v{i}"), 1000)
    assert len(tcg._TOKENIZERS) == tcg.MAX_TOKEN_TABLES
    assert not ARTIFACTS.contains(("matcher", id(oldest), "g"))
