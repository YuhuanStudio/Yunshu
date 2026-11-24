"""The research extractor parses the body once, reads the published date before the sanitizer drops the meta tags, and an
empty document is an empty result (lxml raised ParserError, which neither except clause caught)."""

from __future__ import annotations

from lxml import html

from yunshu_gateway.server_tools.research import extract as ex


def test_empty_document_is_empty_not_an_exception():
    assert ex.extract("", "https://e.com/") == ("", "")
    assert ex.extract_with_metadata("", "https://e.com/") == ("", "", None)
    assert ex.extract_with_metadata("   ", "https://e.com/") == ("", "", None)


def test_date_is_read_and_the_body_is_parsed_once(monkeypatch):
    calls = []
    page = (
        '<html><head><title>T</title><meta property="article:published_time" content="2025-03-04T10:00:00Z"></head>'
        '<body><h1>Head</h1><p style="display:none">hidden</p><p>Visible text.</p></body></html>'
    )
    real = html.fromstring
    monkeypatch.setattr(
        ex.html,
        "fromstring",
        lambda *a, **k: calls.append(a[0] is page) or real(*a, **k),
    )
    title, text, date = ex.extract_with_metadata(page, "https://e.com/")
    assert date == "2025-03-04T10:00:00Z" and title == "T"
    assert "Visible text." in text and "hidden" not in text
    assert calls.count(True) == 1
