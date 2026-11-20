"""llguidance constraints after ``rollback``: the next-token set equals a fresh constraint replayed with the tokens that stayed.

Constrained speculative decode checkpoints before a draft window, advances through the draft and rolls back to the
accepted prefix (constrained_spec.ConstraintGuide). A stale cache after the rollback would mask tokens of the abandoned
branch and break spec-on == spec-off.
"""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

pytest.importorskip("llguidance")


@pytest.fixture(scope="module")
def tok():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    corpus = [
        json.dumps(
            {"name": "Ada Lovelace", "age": 36, "tags": ["math", "poetry"], "x": 12.5}
        ),
        json.dumps({"city": "Taipei", "ok": True, "n": [1, 2, 3], "p": 0.25}),
        "The quick brown fox jumps over the lazy dog 0123456789 3.14159",
    ] * 20
    t.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=400,
            special_tokens=["<eos>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    return PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>")


SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": 6},
        "age": {"type": "integer"},
        "x": {"type": "number", "minimum": 0, "maximum": 99.5},
    },
    "required": ["name", "age", "x"],
    "additionalProperties": False,
}


def _make(tok, kind):
    from yunshu_engine.grammar_constraint import (
        CfgGrammarConstraint,
        LlgJsonSchemaConstraint,
    )

    if kind == "json":
        return LlgJsonSchemaConstraint(SCHEMA, tokenizer=tok)
    return CfgGrammarConstraint(
        'start: ("ab" | "a" "c") ("ab" | "ac" | "b")+ "!"', tokenizer=tok
    )


def _feed(c, tok, tid):
    if hasattr(c, "advance_token"):
        c.advance_token(tid)
    else:
        c.advance(tok.decode([tid]))


def _allowed(c, tok):
    got = set(c.get_allowed_tokens(tok, []))
    mask = c.allowed_mask(tok, len(tok))
    if mask is not None:
        assert set(np.flatnonzero(np.array(mask)).tolist()) == got
    return got


@pytest.mark.parametrize("kind", ["json", "cfg"])
def test_rollback_then_another_branch_matches_a_fresh_replay(tok, kind):
    rng = random.Random(11 if kind == "json" else 12)
    checked = 0
    for _ in range(40):
        c = _make(tok, kind)
        kept: list[int] = []
        for _step in range(rng.randint(0, 6)):
            allowed = sorted(_allowed(c, tok) - {tok.eos_token_id})
            if not allowed:
                break
            tid = rng.choice(allowed)
            _feed(c, tok, tid)
            kept.append(tid)
        cp = c.checkpoint()
        # branch A: the draft window the target rejects; masks are read on the way (they fill every cache)
        for _step in range(rng.randint(1, 6)):
            allowed = sorted(_allowed(c, tok) - {tok.eos_token_id})
            if not allowed:
                break
            _feed(c, tok, rng.choice(allowed))
        c.rollback(cp)
        # branch B: the accepted continuation
        for _step in range(rng.randint(1, 6)):
            fresh = _make(tok, kind)
            for t in kept:
                _feed(fresh, tok, t)
            want = _allowed(fresh, tok)
            assert _allowed(c, tok) == want, (kind, kept)
            checked += 1
            allowed = sorted(want - {tok.eos_token_id})
            if not allowed:
                break
            tid = rng.choice(allowed)
            _feed(c, tok, tid)
            kept.append(tid)
    assert checked > 40


def _merged_piece(tok):
    """A two-letter vocabulary entry: advance(piece) is one token, advance(c0) + advance(c1) are two."""
    for t in tok.get_vocab():
        if (
            len(t) == 2
            and t.isalpha()
            and t.isascii()
            and "a" not in t
            and len(tok.encode(t)) == 1
        ):
            return t
    pytest.skip("the test vocabulary has no two-letter merge")


def test_allowed_cache_is_keyed_by_the_whole_prefix_not_the_token_count(tok):
    """Two branches reach the same token count with different text (and the same text with different token counts):
    the served allowlist is always the fresh computation. The text path (``advance``) keeps one cache across a
    rollback; keyed by count with a single text stamp it served the abandoned branch's set."""
    from yunshu_engine.grammar_constraint import CfgGrammarConstraint

    piece = _merged_piece(tok)
    grammar = f'start: "a" "z" | "{piece}" "y"'
    c = CfgGrammarConstraint(grammar, tokenizer=tok)
    cp = c.checkpoint()
    c.advance("a")  # 1 token
    first = set(c.get_allowed_tokens(tok, []))  # cache[1], stamped "a"
    c.rollback(cp)
    for ch in (
        piece
    ):  # the same text as the piece but 2 tokens: cache[2], stamped with the piece
        c.advance(ch)
    assert set(c.get_allowed_tokens(tok, [])) != first
    c.rollback(cp)
    c.advance(
        piece
    )  # the piece as ONE token: count 1 again, text equal to the last stamp
    fresh = CfgGrammarConstraint(grammar, tokenizer=tok)
    fresh.advance(piece)
    assert set(c.get_allowed_tokens(tok, [])) == set(fresh.get_allowed_tokens(tok, []))
    assert set(c.get_allowed_tokens(tok, [])) != first


def test_rollback_clears_the_allowed_cache(tok):
    from yunshu_engine.grammar_constraint import CfgGrammarConstraint

    c = CfgGrammarConstraint('start: ("ab" | "ac") "d"', tokenizer=tok)
    cp = c.checkpoint()
    c.advance("a")
    c.get_allowed_tokens(tok, [])
    assert c._allowed_cache
    c.rollback(cp)
    assert not c._allowed_cache
