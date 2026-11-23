"""MTP rows on the round driver under a grammar guide emit exactly what the serial (spec off) masked
decode emits: tokens, and the reported logprobs, whatever the drafts are.

Re-creates the deleted single-request MTP lane coverage (test_constrained_spec.py guide + mtp tests,
PU-1) on the packed layer, the layer that serves Qwen3.5 MTP rows. The generic layer takes no drafter
(the generic adapter refuses one), so it cannot host MTP rows and is not tested here. The grammars are real
llguidance constraints over a byte-level toy tokenizer; the model is the tiny Qwen3.5 of
test_round_driver.py (random weights, so the greedy masked choice is driven by the grammar).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.unit.driver_layers import layer_for

mx = pytest.importorskip("mlx.core")
pytest.importorskip("llguidance")
pytest.importorskip("mlx_vlm")
tokenizers = pytest.importorskip("tokenizers")

from tests.unit.test_round_driver import (  # noqa: E402
    _tiny,
    one_atom_prefill_segments,  # noqa: F401  (autouse: pins prefill of the tiny model)
    restore_probe_lane_mode,  # noqa: F401  (autouse)
)
from yunshu_engine.batch_runner import ConstraintProcessor  # noqa: E402
from yunshu_engine.constrained_spec import ConstraintGuide  # noqa: E402
from yunshu_engine.grammar_constraint import ConstraintFactory  # noqa: E402
from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402

VOCAB = 512
N = 40
PROMPT = [(7 * i + 11) % 500 for i in range(24)]
SPECIALS = ["<tool_call>", "</tool_call>", "<think>", "</think>", "<eos>"]
# 18 tokens each (one byte per token): a 3-token grammar ends before a draft window can open
WORDS = ("abc" * 6, "xyz" * 6)
SPECS = {
    "cfg": f'start: "{WORDS[0]}" | "{WORDS[1]}"',
    "regex": f"({WORDS[0]}|{WORDS[1]})",
    "choice": list(WORDS),
    "json_schema": {
        "type": "object",
        "properties": {"k": {"enum": list(WORDS)}},
        "required": ["k"],
        "additionalProperties": False,
    },
}


def _byte_alphabet() -> dict[str, int]:
    """GPT-2's byte -> printable char map, so each byte is one token."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAC + 1))
        + list(range(0xAE, 0xFF + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): i for i, c in enumerate(cs)}


@pytest.fixture(scope="module")
def toy():
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE(vocab=_byte_alphabet(), merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(
        [AddedToken(s, special=False, normalized=False) for s in SPECIALS[:-1]]
    )
    tok.add_special_tokens([AddedToken(SPECIALS[-1], special=True, normalized=False)])
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>")


@pytest.fixture(scope="module")
def tiny():
    from yunshu_engine.kernels.ragged_attention import tile_ready

    if not mx.metal.is_available() or not tile_ready():
        pytest.skip("needs M5-class tensor ops")
    return _tiny()


def _guide(hf, kind):
    """A fresh serial processor wrapped as the driver's bitmask guide (as the runner builds it)."""
    constraint = ConstraintFactory.create(kind, SPECS[kind], hf)
    return ConstraintGuide(ConstraintProcessor(constraint, hf), VOCAB)


def _legal(hf, tokens, kind):
    text = hf.decode(
        [t for t in tokens if t != hf.eos_token_id], skip_special_tokens=True
    )
    if kind == "json_schema":
        return json.loads(text)["k"] in WORDS
    return text in WORDS


def _run(
    lm, drafter, hf, make_guide, *, oracle=None, accuracy=1.0, logprobs=False, top=0
):
    """Drain one guided row. ``oracle`` (the spec-off tokens) drives the drafts: position ``j`` of a
    window is right when ``(generated + j) % 10 < accuracy * 10``, else wrong. ``accuracy=None``
    with no oracle keeps the untrained MTP head's own (mostly wrong) drafts."""
    d = RoundDriver(
        lm, layer=layer_for(lm), drafter=drafter, stop_tokens={hf.eos_token_id}
    )
    if oracle is not None:

        def draft(rows, heads, depths, first=None):
            out = []
            for row, depth in zip(rows, depths, strict=True):
                start = row.generated
                got = list(oracle[start : start + depth])
                got += [0] * (
                    depth - len(got)
                )  # a head always drafts the full depth (the tree shape is that wide)
                for j in range(len(got)):
                    if (start + j) % 10 >= round(accuracy * 10):
                        got[j] = (got[j] + 1) % VOCAB
                out.append(mx.array(got, dtype=mx.int32))
            return out

        d.head.draft = draft
    d.add(
        Request(
            PROMPT,
            N,
            handle=0,
            guide=make_guide(),
            logprobs=logprobs,
            top_logprobs=top,
            draft=drafter
            is not None,  # Request.draft defaults to off: without it no row ever drafts
        )
    )
    events = []
    while d.busy():
        events += d.step()
    tokens = [e.token for e in events if e.token is not None]
    reports = [e.logprob for e in events if e.token is not None]
    return tokens, reports, d


def _serial_reference(lm, hf, kind, *, logprobs=False, top=0):
    return _run(lm, None, hf, lambda: _guide(hf, kind), logprobs=logprobs, top=top)


def _assert_mtp_equals_serial(lm, head, hf, kind, accuracy, make_on=None):
    ref, _, _ = _serial_reference(lm, hf, kind)
    assert _legal(hf, ref, kind), f"the serial masked decode left the grammar: {ref}"
    got, _, d = _run(
        lm,
        head,
        hf,
        make_on or (lambda: _guide(hf, kind)),
        oracle=ref if accuracy is not None else None,
        accuracy=accuracy,
    )
    assert got == ref
    return d


@pytest.mark.parametrize("kind", list(SPECS))
@pytest.mark.parametrize("accuracy", [None, 0.0, 0.7, 1.0])
def test_guided_mtp_rows_emit_the_serial_masked_tokens(tiny, toy, kind, accuracy):
    lm, head = tiny
    d = _assert_mtp_equals_serial(lm, head, toy, kind, accuracy)
    if accuracy == 1.0:
        # the drafts really ran through the verify path (not a vacuous pass)
        assert d.drafted > 0 and d.accepted > 0


@pytest.mark.parametrize("kind", ["cfg", "json_schema"])
@pytest.mark.parametrize("top", [0, 5])
@pytest.mark.parametrize("accuracy", [0.7, 1.0])
def test_guided_mtp_logprobs_equal_the_serial_masked_logprobs(
    tiny, toy, kind, top, accuracy
):
    """Reported logprobs (chosen and top-k) of MTP rows under a mask equal the serial masked row's,
    exactly (tolerance 0.0, as the deleted lane test asserted)."""
    lm, head = tiny
    ref, ref_lp, _ = _serial_reference(lm, toy, kind, logprobs=True, top=top)
    assert _legal(toy, ref, kind)
    got, got_lp, d = _run(
        lm,
        head,
        toy,
        lambda: _guide(toy, kind),
        oracle=ref,
        accuracy=accuracy,
        logprobs=True,
        top=top,
    )
    assert got == ref
    assert got_lp == ref_lp
    assert d.drafted > 0


def test_detects_a_broken_mask(tiny, toy):
    """Mutation: the speculative run's grammar mask allows every token. The equality against the serial
    masked decode must fail (the test above would catch the mask going unapplied on MTP rows)."""
    lm, head = tiny
    kind = "cfg"

    def all_allowed():
        guide = _guide(toy, kind)
        words = guide.words
        guide.mask = lambda: np.full((words,), -1, dtype=np.int32)
        return guide

    with pytest.raises(AssertionError):
        _assert_mtp_equals_serial(lm, head, toy, kind, 1.0, make_on=all_allowed)
