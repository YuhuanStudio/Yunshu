"""The spec-on vs spec-off text comparison fails closed."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import stream_text_compare as cmp  # noqa: E402


def run(*shas):
    return {"kinds": {"prose": {"streams": [{"text_sha": s} for s in shas]}}}


def test_equal_digests_pass_and_a_difference_fails():
    assert cmp.compare(run("a", "b"), run("a", "b")) == []
    assert cmp.compare(run("a", "b"), run("a", "c"))


def test_nothing_compared_or_missing_digest_fails():
    assert cmp.compare({"kinds": {}}, {"kinds": {}})
    assert cmp.compare(run(None), run(None))
