"""blocks/head.py keeps only the logprob reductions something calls (H-1a): the 1-D ``top_logprobs`` and ``logprob_entry`` had no caller."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.blocks import head  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GONE = ("top_logprobs", "logprob_entry")


@pytest.mark.parametrize("name", GONE)
def test_the_dead_helper_is_gone(name):
    assert not hasattr(head, name)


@pytest.mark.parametrize("name", GONE)
def test_nothing_references_the_dead_helper(name):
    pattern = re.compile(
        rf"(?<![\w.]){re.escape(name)}\(|head\.{re.escape(name)}\b|import[^\n]*\b{re.escape(name)}\b"
    )
    hits = []
    for base in ("python", "tests", "scripts"):
        for path in (ROOT / base).rglob("*.py"):
            if "__pycache__" in path.parts or path == Path(__file__).resolve():
                continue
            if pattern.search(path.read_text(errors="replace")):
                hits.append(str(path.relative_to(ROOT)))
    assert not hits, hits


def test_the_surviving_reductions_are_the_ones_callers_use():
    for name in ("top_logprobs_rows", "top_logprobs_device", "device_topk_supported"):
        assert callable(getattr(head, name))
