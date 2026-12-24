"""The stray-English guard acts only in Chinese prose, on words the prompt does not use (B-505)."""

import pytest

from yunshu_engine import zh_guard


class Tokens:
    """One id per piece; ``decode`` joins them."""

    PIECES = [
        "中",
        "文",
        "，",
        " suddenly",
        " git",
        " Python",
        " cm",
        "`",
        "```",
        "$",
        "\n",
        " ",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "suddenly",
        " the",
        "\ufffd",
    ]

    def get_vocab(self):
        return {p: i for i, p in enumerate(self.PIECES)}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.PIECES[i] for i in ids)

    def id(self, piece):
        return self.PIECES.index(piece)


def ids(tok, *pieces):
    return [tok.id(p) for p in pieces]


def guard(prompt=("中",)):
    tok = Tokens()
    return tok, zh_guard.ChineseEnglishGuard(tok, ids(tok, *prompt), 5.0)


def test_words_are_lower_case_word_tokens_the_prompt_does_not_use():
    tok, g = guard(("中", " git"))
    banned = {tok.PIECES[i] for i in g.banned}
    assert banned == {
        " suddenly",
        "suddenly",
        " the",
    }  # not " git" (used), " Python" (name), " cm" (short)


@pytest.mark.parametrize(
    "answer,prose",
    [
        (["中"], True),
        (["中", "，", " "], True),
        (["中", " suddenly"], False),
        (["中", "`"], False),
        (["中", "`", "中"], False),
        (["中", "`", "中", "`", "中"], True),
        (["中", "```", "\n", "中"], False),
        (["中", "```", "中", "```", "中"], True),
        (["中", "$", "中"], False),
        (["中", "$", "中", "$", "中"], True),
        (["中", "<tool_call>", "中"], False),
        (["中", "<tool_call>", "</tool_call>", "中"], True),
        (["\ufffd"], True),
    ],
)
def test_where_it_acts(answer, prose):
    tok, g = guard()
    context = ids(tok, "中") + ids(tok, *answer)
    assert g.state(context).prose() is prose
    # the same answer reached as committed tokens plus an uncommitted window
    tok, g = guard()
    head, window = context[:2], context[2:]
    assert g.state(head, window).prose() is prose
    assert g.state(context).prose() is prose


def test_window_tokens_are_not_kept():
    tok, g = guard()
    context = ids(tok, "中", "中")
    assert not g.state(context, ids(tok, "```")).prose()
    assert g.state(context).prose()


def test_a_prompt_that_opened_thinking_starts_inside_it():
    tok = Tokens()
    g = zh_guard.ChineseEnglishGuard(tok, ids(tok, "中", "<think>"), 5.0)
    context = ids(tok, "中", "<think>", "中")
    assert not g.state(context).prose()
    assert g.state(context + ids(tok, "</think>", "中")).prose()


def test_drafting_rows_can_carry_it():
    from yunshu_engine.round_driver.driver import generic_processors, windowable
    from yunshu_engine.text_logit_processors import GeneratedTokenPenalty

    _tok, g = guard()
    both = [g, GeneratedTokenPenalty(0.0, 1.5)]
    assert windowable(both) and generic_processors(both)


def test_the_mask_is_the_same_on_a_window_row_as_on_the_serial_step():
    mx = pytest.importorskip("mlx.core")
    from yunshu_engine.round_driver.contracts import window_processed

    tok, g = guard()
    committed = ids(tok, "中", "中")
    logits = mx.zeros((2, len(tok.PIECES)))
    window = window_processed(
        [g], logits, committed, 0, tokens=[committed[-1], tok.id(" suddenly")]
    )
    serial = g.follow_context(committed, logits[:1])
    assert window[0].tolist() == serial[0].tolist()
    assert serial[0].tolist()[tok.id(" suddenly")] == -5.0
    assert window[1].tolist() == [0.0] * len(
        tok.PIECES
    )  # after an English word nothing is lowered


def test_the_guard_is_off_unless_asked(monkeypatch):
    from yunshu_engine import settings

    monkeypatch.delenv("YUNSHU_CHINESE_ENGLISH_PENALTY", raising=False)
    assert settings.get("YUNSHU_CHINESE_ENGLISH_PENALTY") == 0.0
    monkeypatch.setenv("YUNSHU_CHINESE_ENGLISH_PENALTY", "8")
    assert settings.get("YUNSHU_CHINESE_ENGLISH_PENALTY") == 8.0


def test_simplified_and_traditional_characters_are_told_apart():
    assert all(map(zh_guard.simplified_only, "这对传说简压数频")) and not any(
        map(zh_guard.simplified_only, "這於處對傳機說于机台中文")
    )
    assert zh_guard.writes_traditional("請說明這個電路的運作")
    assert not zh_guard.writes_traditional("请说明这个电路的运作")
    assert not zh_guard.writes_traditional("Explain the circuit.")


def test_simplified_tokens_are_lowered_only_for_a_traditional_prompt():
    class Han(Tokens):
        PIECES = [*Tokens.PIECES, "請說明這個", "这", "请说明这个"]

    tok = Han()
    traditional = zh_guard.ChineseEnglishGuard(tok, [tok.id("請說明這個")], 5.0)
    assert [tok.PIECES[i] for i in traditional.foreign] == ["这", "请说明这个"]
    quoting = zh_guard.ChineseEnglishGuard(
        tok, [tok.id("請說明這個"), tok.id("这")], 5.0
    )
    assert [tok.PIECES[i] for i in quoting.foreign] == ["请说明这个"]
    simple = zh_guard.ChineseEnglishGuard(tok, [tok.id("请说明这个")], 5.0)
    assert simple.foreign == []
