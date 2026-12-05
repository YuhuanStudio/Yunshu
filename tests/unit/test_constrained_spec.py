"""Exact constrained verification, forced windows and accepted target logprobs."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from yunshu_engine.arch.qwen35 import mtp_lane
from yunshu_engine.batch_runner import _DONE, BatchRunner


@pytest.mark.parametrize("kind", ["mtp", "dflash"])
@pytest.mark.parametrize("constrained", [False, True])
def test_guided_logprob_request_keeps_spec(monkeypatch, kind, constrained):
    monkeypatch.setitem(mtp_lane._STATE, "enabled", True)
    runner = BatchRunner(
        SimpleNamespace(
            language_model=SimpleNamespace(
                speculative_verify_dflash_hidden=lambda: None
            )
        ),
        None,
        drafter=SimpleNamespace(supports_greedy_draft_argmax=True),
        draft_kind=kind,
    )
    captured = []

    def submit(job):
        captured.append(job)
        job.out.put(_DONE)

    monkeypatch.setattr(runner, "_submit", submit)
    guide = SimpleNamespace(constrained=constrained)
    list(runner.iter_tokens([1, 2], max_tokens=3, guide=guide, logprobs=True))
    assert captured[0].use_draft


from yunshu_engine import tool_call_grammar as tcg  # noqa: E402
from yunshu_engine.batch_runner import ConstraintProcessor  # noqa: E402
from yunshu_engine.constrained_spec import (  # noqa: E402
    ConstraintGuide,
    SpecRequest,
    forced_tokens,
    normalize_rows,
)
from yunshu_engine.grammar_constraint import ConstraintFactory  # noqa: E402

SPECIALS = [
    "<tool_call>",
    "</tool_call>",
    "<think>",
    "</think>",
    "<tool_response>",
    "</tool_response>",
    "<eos>",
]


def byte_level_alphabet() -> dict[str, int]:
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
    return {chr(c): i for i, c in enumerate(cs[i] for i in range(len(bs)))}


@pytest.fixture(scope="module")
def toy():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = byte_level_alphabet()
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    from tokenizers import AddedToken

    tok.add_special_tokens(
        [AddedToken(s, special=False, normalized=False) for s in SPECIALS[:-1]]
    )
    tok.add_special_tokens([AddedToken(SPECIALS[-1], special=True, normalized=False)])
    hf = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>")
    return hf


def ids_of(hf, text: str) -> list[int]:
    out: list[int] = []
    i = 0
    marks = {s: hf.convert_tokens_to_ids(s) for s in SPECIALS}
    while i < len(text):
        for s, tid in marks.items():
            if text.startswith(s, i):
                out.append(tid)
                i += len(s)
                break
        else:
            out.extend(hf.encode(text[i], add_special_tokens=False))
            i += 1
    return out


def make_grammar(hf, forced=False):
    vocab = len(hf) + 4
    llt = tcg.llg_tokenizer(hf, vocab)
    tools = tcg.normalize_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "ab",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "k": {"type": "string"},
                            "n": {"type": "integer"},
                        },
                    },
                },
            }
        ]
    )
    start = hf.convert_tokens_to_ids("<tool_call>")
    end = hf.convert_tokens_to_ids("</tool_call>")
    lark = tcg.build_xml_grammar(
        tools,
        start_id=start,
        end_id=end,
        text_specials=[hf.convert_tokens_to_ids(s) for s in SPECIALS[:6]],
        validate_json=lambda schema: True,
        forced=forced,
    )
    return tcg.ToolGrammar(
        lark,
        llt,
        start_id=start,
        end_id=end,
        think_end_id=hf.convert_tokens_to_ids("</think>"),
        forced=forced,
        style="xml",
    )


def make_guide(hf, kind):
    spec = {
        "cfg": 'start: "abc" | "xyz"',
        "regex": "(abc|xyz)",
        "choice": ["abc", "xyz"],
        "json_schema": {
            "type": "object",
            "properties": {"k": {"enum": ["abc", "xyz"]}},
            "required": ["k"],
            "additionalProperties": False,
        },
    }[kind]
    constraint = ConstraintFactory.create(kind, spec, hf)
    return ConstraintGuide(ConstraintProcessor(constraint, hf), len(hf) + 4)


def test_forced_window_preserves_committed_state(toy):
    guide = make_guide(toy, "cfg")
    assert forced_tokens(guide, 8) == []  # a or x is a real model choice
    guide.feed(ids_of(toy, "a")[0])
    assert forced_tokens(guide, 2) == ids_of(toy, "bc")
    assert guide.processor._generated == ids_of(toy, "a")
    # Planning an illegal draft must leave the live native matcher usable.
    guide.plan(ids_of(toy, "zbc"), 4)
    assert forced_tokens(guide, 2) == ids_of(toy, "bc")
    assert not guide.processor._constraint._ckpt_stack


def test_native_mask_pads_model_vocab_with_forbidden_tokens(toy):
    c = ConstraintFactory.create("cfg", 'start: "abc"', toy)
    guide = ConstraintGuide(ConstraintProcessor(c, toy), len(toy) + 128)
    mask = guide.mask()
    import numpy as np

    bits = np.unpackbits(mask.view(np.uint8), bitorder="little")
    assert not bits[len(toy) :].any()
    assert bits[ids_of(toy, "a")[0]]


def test_native_mask_with_tokenizer_wider_than_model_head(toy):
    """gemma-3: 262145 tokenizer ids against 262144 logits; the matcher's buffer is one word wider than the model's
    (modv2-int-g3card: json_schema probe 500, ValueError Invalid buffer size)."""
    import numpy as np

    c = ConstraintFactory.create("cfg", 'start: "abc"', toy)
    # one bitmask word narrower than the tokenizer
    model_vocab = ((len(toy) + 31) // 32 - 1) * 32
    assert ids_of(toy, "a")[0] < model_vocab < len(toy)
    guide = ConstraintGuide(ConstraintProcessor(c, toy), model_vocab)
    mask = guide.mask()
    assert mask.shape == (guide.words,) == (model_vocab // 32,)
    bits = np.unpackbits(mask.view(np.uint8), bitorder="little")
    assert bits[ids_of(toy, "a")[0]]


@pytest.mark.parametrize("kind", ["cfg", "regex", "choice", "json_schema", "inhouse"])
def test_guide_masks_are_exactly_the_existing_serial_processor(toy, kind):
    from yunshu_engine.json_schema import JsonSchemaConstraint
    from yunshu_engine.tool_call_grammar import apply_bitmask

    def make():
        if kind == "inhouse":
            return JsonSchemaConstraint(
                {
                    "type": "object",
                    "properties": {"k": {"type": "string"}},
                    "required": ["k"],
                    "additionalProperties": False,
                }
            )
        return make_guide(toy, kind).processor._constraint

    serial = ConstraintProcessor(make(), toy)
    guide = ConstraintGuide(ConstraintProcessor(make(), toy), len(toy) + 128)
    script = ids_of(
        toy, '{"k":"abc"}' if kind in ("json_schema", "inhouse") else "abc"
    ) + [toy.eos_token_id]
    logits = mx.arange(len(toy) + 128, dtype=mx.float32)[None]
    out = serial(mx.array([0]), logits)
    for token in script:
        native = apply_bitmask(logits, guide.mask())
        assert mx.array_equal(out, native).item()
        guide.feed(token)
        out = serial.process_last_token(token, logits)


def test_probe_does_not_close_a_live_tool_call(toy, caplog):
    grammar = make_grammar(toy)
    guide = grammar.guide()
    guide.feed(grammar.start_id)
    # Probe the whole call through plan (its close must not affect counters/logs).
    body = ids_of(toy, "<function=ab>\n</function>") + [grammar.end_id]
    before = guide.checkpoint()
    guide.plan(body, len(body) + 1)
    assert guide.checkpoint() == before
    assert guide._planning == 0 and guide.calls == 0
    assert not any("tool call closed" in r.message for r in caplog.records)


def test_first_report_uses_the_distribution_already_sampled():
    request = SpecRequest(True, 2)
    request.first_probs = mx.array([[-0.125, -2.75]])
    lp, top = request.take(0)
    assert lp == -0.125 and top == [(0, -0.125), (1, -2.75)]
    assert request.first_probs is None


def test_serial_verify_routing_restored_on_error(monkeypatch):
    from yunshu_engine.constrained_spec import exact_verify
    from yunshu_engine.kernels import batch_invariant, omlx
    from yunshu_engine.kernels.omlx import verify_qmm as qmm

    monkeypatch.setitem(batch_invariant._STATE, "installed", True)
    monkeypatch.setitem(omlx._STATE, "row_exact", False)
    monkeypatch.setitem(batch_invariant._STATE, "providers", omlx.invariant_providers())
    before = qmm._is_armed(), qmm.is_row_exact_armed()
    request = SpecRequest(True)
    request.processors = [object()]
    with pytest.raises(RuntimeError, match="abort"):
        with exact_verify(request):
            assert omlx._STATE["row_exact"] and qmm.is_row_exact_armed()
            raise RuntimeError("abort")
    assert not omlx._STATE["row_exact"]
    assert (qmm._is_armed(), qmm.is_row_exact_armed()) == before


def test_greedy_uses_serial_normalized_tie_breaking():
    from yunshu_engine.constrained_spec import target_rows

    logits = mx.array([[[0.0001, 0.00010002, 0.0]]], dtype=mx.float32)
    serial = normalize_rows(logits)
    assert mx.argmax(logits).item() == 1
    assert mx.argmax(serial).item() == 0  # subtraction rounded the two maxima to a tie
    target, _ = target_rows(logits, None, 1, None, SpecRequest(True))
    assert target.item() == mx.argmax(serial).item()


def test_stock_singleton_prefill_then_dense_verify_representation():
    from mlx_vlm.models.cache import BatchKVCache, KVCache

    from yunshu_engine.constrained_spec import (
        finish_serial_prefill,
        prepare_serial_prefill,
    )

    gen = SimpleNamespace(
        _prompt_batch=SimpleNamespace(prompt_cache=[BatchKVCache([0])])
    )
    prepare_serial_prefill(gen)
    cache = gen._prompt_batch.prompt_cache[0]
    assert isinstance(cache, KVCache)
    cache.keys = mx.ones((1, 1, 2, 2), dtype=mx.bfloat16)
    cache.values = mx.full((1, 1, 2, 2), 2, dtype=mx.bfloat16)
    cache.offset = 2
    gen._generation_batch = SimpleNamespace(prompt_cache=[cache])
    gen._prompt_batch = None
    finish_serial_prefill(gen)
    dense = gen._generation_batch.prompt_cache[0]
    assert isinstance(dense, BatchKVCache)
    assert dense.left_padding is None and dense.offset == 2
    assert mx.array_equal(dense.keys[..., :2, :], cache.keys).item()
    assert mx.array_equal(dense.values[..., :2, :], cache.values).item()


def test_serial_verify_with_a_family_that_has_no_one_row_arming(monkeypatch):
    """The shared module arms only what the family's providers declare (here nothing): serial verify is on
    for the block and restored, and no family module is imported."""
    from yunshu_engine import constrained_spec as cs
    from yunshu_engine.kernels import batch_invariant

    bare = batch_invariant.Providers()
    monkeypatch.setitem(batch_invariant._STATE, "installed", True)
    monkeypatch.setitem(batch_invariant._STATE, "providers", bare)
    request = SpecRequest(True)
    request.processors = [object()]
    with cs.exact_verify(request):
        assert cs._SERIAL_VERIFY
    assert not cs._SERIAL_VERIFY
