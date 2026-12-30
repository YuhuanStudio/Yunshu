"""Audio clauses retain token places while the written Markdown stays intact."""

from yunshu_engine.spoken_text import Clauses, selected


class Characters:
    def encode(self, text, **kw):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(c) for c in ids)


def test_first_clause_starts_at_twelve_and_then_at_punctuation():
    tok = Characters()
    c = Clauses(tok)
    raw = "這是超過十二個中文字的第一個句子，然後繼續說話。"
    out = []
    first_at = None
    for i, token in enumerate(tok.encode(raw)):
        c.feed(token)
        while clause := c.take():
            if first_at is None:
                first_at = i + 1
            out.append(tok.decode(clause.ids))
            assert [raw[p] for p in clause.places] == list(out[-1])
    while clause := c.take(final=True):
        out.append(tok.decode(clause.ids))
    assert first_at == 12 and "".join(out) == raw


def test_code_tables_and_links_are_not_spoken():
    raw = "Hello `secret()` world.\n```python\nnot spoken\n```\n| a | b |\n| --- | --- |\n[link](https://example.org) https://example.com bye!"
    text, places = selected(raw)
    assert "secret" not in text and "spoken" not in text and "example" not in text
    assert "link" not in text and "|" not in text
    assert text == "Hello  world.\n\n  bye!"
    assert "".join(raw[p] for p in places) == text


def test_incomplete_code_link_and_url_never_leak_on_a_stream_boundary():
    for text in (
        "`never say me",
        "```python\nnever say me",
        "[never say me",
        "[label](https://never",
        "https://never.example",
    ):
        assert selected(text)[0] == ""


def test_tokens_after_omitted_markup_use_their_original_hidden_places():
    tok = Characters()
    c = Clauses(tok)
    raw = "hi `code` there."
    for token in tok.encode(raw):
        c.feed(token)
    clause = c.take(final=True)
    assert tok.decode(clause.ids) == "hi  there."
    assert [raw[p] for p in clause.places] == list("hi  there.")
