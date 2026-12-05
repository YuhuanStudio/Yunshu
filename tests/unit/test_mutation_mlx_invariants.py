"""Mutation-survivor kills that need MLX: row slots / packing, sampler filters, logits processors, constrained
state restore, SSE chunk formatting (MUTATION_1126). Run on the M3 tier (mlx)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import mlx.core as mx

from yunshu_engine.constraint_eos import GrammarDeadEndError
from yunshu_engine.json_schema import JsonSchemaConstraint
from yunshu_engine.keyed_sampling import top_k_filter, top_p_filter, typical_filter
from yunshu_engine.round_driver.batch import Pack, Slots
from yunshu_engine.sampling_processors import (
    ConstraintProcessor,
    LogitBiasProcessor,
    TokenMaskProcessor,
)

NEG = float("-inf")


# ---------------------------------------------------------------- row slots and packing


def test_pack_pads_each_row_with_its_own_last_token():
    pack = Pack([2, 3], 3)
    a = mx.array([[10], [11], [20], [21], [22]], dtype=mx.float32)
    out = pack.pad(a)
    assert out.reshape(2, 3).tolist() == [[10, 11, 11], [20, 21, 22]]
    assert pack.unpad(out).reshape(-1).tolist() == [10, 11, 20, 21, 22]


def test_released_slots_are_handed_out_once():
    slots = Slots(1)
    a, b = slots.alloc(), slots.alloc()
    slots.release(a)
    c = slots.alloc()
    d = slots.alloc()
    assert len({b, c, d}) == 3  # a double free would give two rows the same slot


def test_read_prefix_returns_the_slots_own_keys():
    slots = Slots(1)
    slots.reserve(64)
    s0, s1 = slots.alloc(), slots.alloc()
    k0 = mx.full((1, 2, 5, 8), 1.0, dtype=mx.bfloat16)
    k1 = mx.full((1, 2, 5, 8), 2.0, dtype=mx.bfloat16)
    slots.write_prefix(0, s0, k0, k0, 5)
    slots.write_prefix(0, s1, k1, k1, 5)
    got_k, got_v = slots.read_prefix(0, s1, 5)
    assert got_k.astype(mx.float32).tolist() == k1.astype(mx.float32).tolist()
    assert got_v.astype(mx.float32).tolist() == k1.astype(mx.float32).tolist()
    got0, _ = slots.read_prefix(0, s0, 5)
    assert got0.astype(mx.float32).tolist() == k0.astype(mx.float32).tolist()


# ---------------------------------------------------------------- sampler filters


def test_top_p_keeps_only_tokens_whose_mass_before_them_is_below_p():
    row = mx.log(mx.array([[0.5, 0.25, 0.125, 0.125]], dtype=mx.float32))
    probs = mx.exp(row - mx.logsumexp(row, axis=-1, keepdims=True))
    before = mx.cumsum(probs, axis=-1) - probs
    p = float(before[0, 1].item())  # exactly the mass before the second token
    kept = (top_p_filter(row, p) > NEG).sum().item()
    assert kept == 1  # the second token is NOT below p, it is equal


def test_typical_p_keeps_tokens_up_to_and_including_the_boundary():
    row = mx.zeros((1, 4), dtype=mx.float32)  # uniform: every token equally typical
    probs = mx.exp(row - mx.logsumexp(row, axis=-1, keepdims=True))
    before = mx.cumsum(probs, axis=-1) - probs
    p = float(before[0, 2].item())
    kept = (typical_filter(row, p) > NEG).sum().item()
    assert kept == 3


def test_top_k_equal_to_vocab_is_no_truncation_and_returns_the_input():
    row = mx.array([[0.0, -1.0, -2.0, -3.0]])
    assert top_k_filter(row, 4) is row
    assert top_k_filter(row, 0) is row


# ---------------------------------------------------------------- logits processors


class _Constraint:
    def __init__(self, allowed):
        self.allowed = allowed
        self.seen: list = []
        self.advanced: list = []

    def get_allowed_tokens(self, tokenizer, generated):
        self.seen.append(list(generated))
        return self.allowed

    def advance(self, text):
        self.advanced.append(text)


_TOK = SimpleNamespace(decode=lambda ids: f"t{ids[0]}")


def test_constraint_processor_passes_the_generated_history_to_the_constraint():
    c = _Constraint([1, 2])
    p = ConstraintProcessor(c, _TOK)
    logits = mx.zeros((1, 5))
    p.process_last_token(3, logits)
    p.process_last_token(4, logits)
    assert c.seen[-1] == [3, 4] and c.advanced == ["t3", "t4"]


def test_empty_allowed_set_is_a_dead_end_that_raises():
    p = ConstraintProcessor(_Constraint([]), _TOK)
    try:
        p(mx.zeros((1,)), mx.zeros((1, 5)))
    except GrammarDeadEndError:
        pass
    else:
        raise AssertionError("a dead end must raise")


def test_isolated_row_records_the_dead_end_instead_of_raising():
    p = ConstraintProcessor(_Constraint([]), _TOK)
    p.isolate = True
    logits = mx.zeros((1, 5))
    out = p(mx.zeros((1,)), logits)
    assert isinstance(p.fault, GrammarDeadEndError)
    assert out.tolist() == logits.tolist()


def _eos_masked(p, logits):
    return float(p._mask(logits)[0, 2].item()) == NEG


def test_min_tokens_masks_eos_until_the_count_is_reached_exactly():
    p = TokenMaskProcessor(eos_ids=[2], min_tokens=2)
    logits = mx.zeros((1, 5))
    assert _eos_masked(p, logits)  # 0 generated
    p.process_last_token(1, logits)
    assert _eos_masked(p, logits)  # 1 generated
    p.process_last_token(1, logits)
    assert not _eos_masked(p, logits)  # 2 generated: allowed


def test_ignore_eos_masks_eos_without_min_tokens_and_min_tokens_without_ignore():
    logits = mx.zeros((1, 5))
    assert _eos_masked(TokenMaskProcessor(eos_ids=[2], ignore_eos=True), logits)
    assert _eos_masked(TokenMaskProcessor(eos_ids=[2], min_tokens=3), logits)
    assert not _eos_masked(TokenMaskProcessor(eos_ids=[2]), logits)


def test_advance_counts_every_committed_token():
    p = TokenMaskProcessor(eos_ids=[2], min_tokens=3)
    p.advance(3)
    assert not _eos_masked(p, mx.zeros((1, 5)))


def test_out_of_range_ids_are_ignored_not_wrapped():
    logits = mx.zeros((1, 5))
    assert TokenMaskProcessor(suppress=[-1])._mask(logits).tolist() == logits.tolist()
    assert LogitBiasProcessor({-1: 5.0})(None, logits).tolist() == logits.tolist()
    assert LogitBiasProcessor({9: 5.0})(None, logits).tolist() == logits.tolist()
    assert LogitBiasProcessor({1: 5.0})(None, logits)[0, 1].item() == 5.0


def test_top_n_sigma_keeps_a_token_exactly_on_the_threshold():
    # two logits 0 and 4: sigma = 2, threshold = 4 - 2 * 2 = 0
    p = TokenMaskProcessor(top_n_sigma=2.0)
    out = p._mask(mx.array([[0.0, 4.0]]))
    assert out.tolist() == [[0.0, 4.0]]


# ---------------------------------------------------------------- constrained decoding state restore


_OBJ = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
}


def test_rollback_restores_the_seen_keys_not_a_shared_reference():
    c = JsonSchemaConstraint(_OBJ)
    c.advance('{"a":1,')
    c.checkpoint()
    c.advance('"b"')
    c.rollback()
    assert c._seen_object_keys == [{"a"}]


def test_rollback_pops_its_snapshot_so_a_second_rollback_is_a_no_op():
    c = JsonSchemaConstraint(_OBJ)
    c.advance("{")
    c.checkpoint()
    c.advance('"a"')
    c.rollback()
    assert c._text_buffer == "{"
    c.advance('"b"')
    c.rollback()  # no checkpoint left
    assert c._text_buffer == '{"b"'


def test_discard_checkpoint_drops_only_the_newest_snapshot():
    c = JsonSchemaConstraint(_OBJ)
    c.advance("{")
    c.checkpoint()
    c.advance('"a"')
    c.checkpoint()
    c.advance(":1")
    c.discard_checkpoint()
    c.rollback()
    assert c._text_buffer == "{"


def test_token_accepted_rejects_text_the_state_does_not_allow_and_restores_state():
    c = JsonSchemaConstraint(_OBJ)
    assert c._token_accepted("{") is True
    assert c._token_accepted("x") is False
    assert c._token_accepted("[") is False
    assert c._text_buffer == "" and c.state.name == "START"


# ---------------------------------------------------------------- SSE chunk formatting


def _chunk(**kw):
    from yunshu_gateway.streaming import format_openai_chunk

    raw = format_openai_chunk("id", "m", **kw)
    assert raw.startswith("data: ") and raw.endswith("\n\n")
    return json.loads(raw[len("data: ") :])


def test_role_only_first_chunk_has_null_content():
    delta = _chunk(delta_content="", include_role=True)["choices"][0]["delta"]
    assert delta["content"] is None and delta["role"] == "assistant"


def test_choice_index_is_carried():
    assert _chunk(delta_content="x", choice_index=2)["choices"][0]["index"] == 2


def test_reasoning_and_tool_calls_travel_together():
    tc = [
        {
            "index": 0,
            "id": "c",
            "type": "function",
            "function": {"name": "f", "arguments": ""},
        }
    ]
    delta = _chunk(delta_content="", thinking_content="why", tool_calls=tc)["choices"][
        0
    ]["delta"]
    assert delta["reasoning_content"] == "why" and delta["tool_calls"] == tc


def test_non_ascii_content_is_not_escaped():
    from yunshu_gateway.streaming import format_openai_chunk

    assert "台北" in format_openai_chunk("id", "m", delta_content="台北")


def test_usage_chunk_has_no_choices():
    from yunshu_gateway.streaming import format_openai_usage_chunk

    obj = json.loads(format_openai_usage_chunk("id", "m", 3, 4)[len("data: ") :])
    assert obj["choices"] == [] and obj["usage"]["prompt_tokens"] == 3


def test_gated_sampler_feeds_the_sampled_free_token_to_the_gate():
    from yunshu_engine.reasoning_gate import ReasoningGate, ThinkGatedSampler

    gate = ReasoningGate(3, [4])
    sampler = ThinkGatedSampler(
        lambda lg: mx.argmax(lg, axis=-1), lambda lg: None, gate
    )
    # eos (4) is blocked while open, so 3 wins
    token = sampler(mx.array([0.0, 0.0, 0.0, 10.0, 20.0]))
    assert int(token) == 3 and gate.open is False
