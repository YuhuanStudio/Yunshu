"""Audio clauses retain token places while the written Markdown stays intact."""

from yunshu_engine.spoken_text import Clauses, selected


class Characters:
    def encode(self, text, **kw):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(c) for c in ids)


def test_pieces_are_ten_tokens_and_the_last_one_is_known():
    tok = Characters()
    c = Clauses(tok)
    raw = "這是超過十二個中文字的第一個句子，然後繼續說話。"
    out, first_at = [], None
    for i, token in enumerate(tok.encode(raw)):
        c.feed(token)
        while clause := c.take():
            first_at = first_at or i + 1
            out.append(clause)
    while clause := c.take(final=True):
        out.append(clause)
    assert first_at == 11  # ten to say and one that shows more is coming
    assert [len(x.ids) for x in out] == [10, 10, 4]
    assert [x.last for x in out] == [False, False, True]
    assert "".join(tok.decode(x.ids) for x in out) == raw
    assert [p for x in out for p in x.places] == list(range(len(raw)))


def test_a_reply_that_ends_exactly_with_a_piece_still_gets_its_end():
    tok = Characters()
    c = Clauses(tok)
    for token in tok.encode("一二三四五六七八九十甲" + " "):
        c.feed(token)
        piece = c.take()
        if piece:
            assert tok.decode(piece.ids) == "一二三四五六七八九十" and not piece.last
    rest = c.take(final=True)
    assert tok.decode(rest.ids).strip() == "甲" and rest.last
    assert c.take(final=True) is None


def test_code_tables_and_links_are_not_spoken():
    raw = "Hello `secret()` world.\n```python\nnot spoken\n```\n| a | b |\n| --- | --- |\n[link](https://example.org) https://example.com bye!"
    text, places = selected(raw)
    assert "secret" not in text and "spoken" not in text and "example" not in text
    assert "link" not in text and "|" not in text
    assert text == "Hello  world.\n  bye!"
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


def test_streaming_cannot_speak_a_partial_url_or_private_tag():
    tok = Characters()
    for omitted in ("https://private.example/code", "<think>private thought</think>"):
        c = Clauses(tok)
        chunks = []
        raw = "hello there " + omitted + " Finished."
        for token in tok.encode(raw):
            c.feed(token)
            while clause := c.take():
                chunks.append(tok.decode(clause.ids))
        while clause := c.take(final=True):
            chunks.append(tok.decode(clause.ids))
        spoken = "".join(chunks)
        assert "private" not in spoken and "https" not in spoken
        assert "think" not in spoken and "<" not in spoken
        assert spoken == "hello there  Finished."


def test_final_plain_word_releases_an_ambiguous_suffix():
    out, _ = spoken("hello there h")
    assert out == [
        "hello there",
        " h",
    ]  # ``h`` may begin a link until the reply is over


def test_tilde_fences_and_indented_code_are_omitted_while_streaming():
    tok = Characters()
    for raw in (
        "~~~python\nsecret()\n~~~",
        "    print('secret')\n",
        "| secret | table |\n",
    ):
        clauses = Clauses(tok)
        spoken = []
        for token in tok.encode(raw):
            clauses.feed(token)
            while clause := clauses.take():
                spoken.append(tok.decode(clause.ids))
        while clause := clauses.take(final=True):
            spoken.append(tok.decode(clause.ids))
        assert not "".join(spoken).strip()


def spoken(raw, tok=None):
    tok = tok or Characters()
    clauses, out = Clauses(tok), []
    for token in tok.encode(raw):
        clauses.feed(token)
        while clause := clauses.take():
            out.append(tok.decode(clause.ids))
    while clause := clauses.take(final=True):
        out.append(tok.decode(clause.ids))
    return out, clauses


def test_a_piece_never_ends_inside_a_word():
    raw = "The Mediterranean climate is mild. It rains in winter."
    out, _ = spoken(raw)
    assert out[0] == "The Mediterranean" and "".join(out) == raw
    ends = [len("".join(out[: k + 1])) for k in range(len(out) - 1)]
    assert not any(raw[e - 1].isalnum() and raw[e].isalnum() for e in ends)


def test_marks_inside_numbers_and_names_do_not_cut():
    raw = "It has 1,000 users and runs Python 3.13 now. Done."
    out, _ = spoken(raw)
    assert "".join(out) == raw
    assert not any(c.rstrip().endswith(("1,", "3.")) for c in out)


def test_a_long_answer_is_not_read_again_from_its_start():
    line = "這是一個普通的句子，它後面還有第二句。\n"
    raw = line * 200

    class Counting(Characters):
        most = 0

        def decode(self, ids):
            self.most = max(self.most, len(ids))
            return super().decode(ids)

    tok = Counting()
    out, clauses = spoken(raw, tok)
    assert "".join(out) == raw
    assert tok.most <= 3 * len(line) and clauses.base > 190 * len(line)


def test_places_stay_right_after_the_window_moved():
    raw = "第一行說完了。\n第二行也說完了。\n第三行。"
    tok, places = Characters(), []
    clauses = Clauses(tok)
    for token in tok.encode(raw):
        clauses.feed(token)
        while clause := clauses.take():
            places += clause.places
    while clause := clauses.take(final=True):
        places += clause.places
    assert places == list(range(len(raw)))


def test_code_over_several_lines_stays_out_when_the_window_moves():
    out, _ = spoken("看這段。\n```python\na = 1\nb = 2\n```\n就這樣。\n")
    assert "".join(out).replace("\n", "") == "看這段。就這樣。"


def test_marks_before_the_first_word_wait_for_it():
    """The voice invents words when it is given a mark alone (heard on the real one, 12-31)."""
    tok = Characters()
    c = Clauses(tok)
    for token in tok.encode("……\n——" * 4):
        c.feed(token)
        assert c.take() is None
    assert c.take(final=True) is None
    out, _ = spoken("——\n好，開始了。")
    assert any(ch.isalnum() for ch in out[0])


def test_a_long_run_of_marks_ends():
    out, _ = spoken("好。" + "\n" * 3000 + "再見。")
    assert "".join(out) == "好。\n再見。"
