"""A fixture corpus for the research main-content extractor: each page lists what its extraction must keep and
must drop (navigation, cookie banner, footer, hidden instruction text). CPU only; pages are synthetic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("trafilatura", reason="the research extra is not installed")

from yunshu_gateway.server_tools.research.extract import extract  # noqa: E402

PAGES = Path(__file__).resolve().parents[1] / "fixtures" / "websearch" / "pages"
EXPECTED = json.loads((PAGES / "expected.json").read_text())


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_extraction_keeps_the_content_and_drops_the_chrome(name):
    spec = EXPECTED[name]
    _title, text = extract((PAGES / f"{name}.html").read_text(), spec["url"])
    for kept in spec["must_contain"]:
        assert kept in text, f"{name}: lost {kept!r}\n{text}"
    for gone in spec["must_not_contain"]:
        assert gone not in text, f"{name}: kept {gone!r}\n{text}"
