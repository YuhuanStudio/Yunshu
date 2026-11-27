"""Kill tests for surviving mutants in wire/encoders/completions.py (scratch, mutation triage)."""

from yunshu_gateway.wire.encoders.completions import (
    CompletionBody,
    CompletionsEncoder,
    format_prompt_logprob_entries,
    format_streaming_logprobs,
    text_chunk,
)
from yunshu_gateway.wire.events import Event, OutputState


class _Tok:
    """id -> 'T<id>' decode; a token whose id is 1 decodes to 'ab', 2 to 'c', 5 to 'X'."""

    _M = {1: "ab", 2: "c", 5: "X"}

    def decode(self, ids):
        return self._M.get(ids[0], f"T{ids[0]}")


def test_text_chunk_without_created_stamps_an_int_time():
    assert isinstance(text_chunk("c", "m", "t")["created"], int)


def test_prompt_logprobs_bos_collapse_needs_only_two_slots():
    # [BOS slot, one prompt token]: the BOS slot is dropped, leaving one entry for 'X'
    out = format_prompt_logprob_entries(
        [None, {"token_id": 5, "logprob": -1.0}], _Tok(), 0, "X"
    )
    assert [e["token"] for e in out] == ["X"]
    assert out[0]["logprob"] is None


def test_prompt_logprobs_without_bos_keep_head_token():
    lps = [{"token_id": 1, "logprob": -0.5}, {"token_id": 2, "logprob": -1.0}]
    out = format_prompt_logprob_entries(lps, _Tok(), 0, "abc")
    assert [e["token"] for e in out] == ["ab", "c"]
    assert [e["logprob"] for e in out] == [-0.5, -1.0]


def test_streaming_logprobs_empty_token_with_id_is_decoded_with_tokenizer():
    lp, _ = format_streaming_logprobs(
        [{"token": "", "token_id": 3, "logprob": -0.1}], tokenizer=_Tok()
    )
    assert lp["tokens"] == ["T3"]


def test_streaming_logprobs_nonempty_token_is_kept_even_with_id():
    lp, _ = format_streaming_logprobs(
        [{"token": "a", "token_id": 3, "logprob": -0.1}], tokenizer=_Tok()
    )
    assert lp["tokens"] == ["a"]


def test_streaming_logprobs_empty_token_without_tokenizer_uses_id_string():
    lp, _ = format_streaming_logprobs([{"token": "", "token_id": 3, "logprob": -0.1}])
    assert lp["tokens"] == ["3"]


def test_streaming_top_alternatives_are_decoded_with_tokenizer():
    entry = {
        "token": "a",
        "logprob": -0.1,
        "top_logprobs": [{"token": "", "token_id": 3, "logprob": -1.0}],
    }
    lp, _ = format_streaming_logprobs([entry], tokenizer=_Tok())
    assert lp["top_logprobs"][0] == {"T3": -1.0}


def test_fresh_encoder_totals_are_zero():
    enc = CompletionsEncoder(completion_id="c", model="m", prompt="p")
    assert (
        enc.prompt_tokens,
        enc.completion_tokens,
        enc.reasoning_tokens,
        enc.cached_tokens,
    ) == (0, 0, 0, 0)


def test_encoder_does_not_attach_logprobs_when_not_requested_even_with_output():
    enc = CompletionsEncoder(
        completion_id="c", model="m", prompt="p"
    )  # logprobs default off
    ev = Event(
        "text",
        "a",
        logprobs=[{"token": "a", "logprob": -0.1}],
        output=object(),
        raw="a",
    )
    (chunk,) = enc.feed(ev, OutputState())
    assert "logprobs" not in chunk["choices"][0]


def test_encoder_attaches_no_logprobs_when_output_missing():
    enc = CompletionsEncoder(completion_id="c", model="m", prompt="p", logprobs=2)
    ev = Event(
        "text", "a", logprobs=[{"token": "a", "logprob": -0.1}], output=None, raw="a"
    )
    (chunk,) = enc.feed(ev, OutputState())
    assert "logprobs" not in chunk["choices"][0]


def test_top_logprobs_cap_is_top_logprobs_when_given_else_logprobs():
    enc = CompletionsEncoder(
        completion_id="c", model="m", prompt="p", logprobs=2, top_logprobs=1
    )
    tops = [{"token": t, "logprob": -float(i)} for i, t in enumerate("abc")]
    ev = Event(
        "text",
        "a",
        logprobs=[{"token": "a", "logprob": -0.1, "top_logprobs": tops}],
        output=object(),
        raw="a",
    )
    (chunk,) = enc.feed(ev, OutputState())
    assert len(chunk["choices"][0]["logprobs"]["top_logprobs"][0]) == 1


def test_top_cap_defaults_to_logprobs_count():
    enc = CompletionsEncoder(completion_id="c", model="m", prompt="p", logprobs=1)
    tops = [{"token": t, "logprob": -float(i)} for i, t in enumerate("abc")]
    ev = Event(
        "text",
        "a",
        logprobs=[{"token": "a", "logprob": -0.1, "top_logprobs": tops}],
        output=object(),
        raw="a",
    )
    (chunk,) = enc.feed(ev, OutputState())
    assert len(chunk["choices"][0]["logprobs"]["top_logprobs"][0]) == 1


def test_fresh_body_index_zero_and_zero_usage():
    body = CompletionBody()
    assert body.index == 0 and body.usage == (0, 0, 0, 0)
    assert body.choice()["index"] == 0


def test_choice_index_argument_overrides_body_index_and_none_falls_back():
    body = CompletionBody(index=2)
    assert body.choice()["index"] == 2
    assert body.choice(7)["index"] == 7


def _body_with(token_logprobs, offsets, prompt_len):
    body = CompletionBody(prompt_len=prompt_len)
    body.add(
        {
            "choices": [
                {
                    "text": "x",
                    "logprobs": {
                        "tokens": ["a"] * len(token_logprobs),
                        "token_logprobs": token_logprobs,
                        "top_logprobs": [{}] * len(token_logprobs),
                        "text_offset": offsets,
                    },
                }
            ]
        }
    )
    return body


def test_average_logprob_of_present_logprobs():
    assert _body_with([-1.0, -3.0], [0, 1], 0).average_logprob() == -2.0


def test_average_logprob_excludes_prompt_tokens_by_offset():
    assert _body_with([-1.0, -3.0], [0, 5], 3).average_logprob() == -3.0


def test_average_logprob_without_logprobs_is_neg_inf():
    assert CompletionBody().average_logprob() == float("-inf")


def test_fresh_encoder_sync_keeps_zero_prompt_tokens():
    enc = CompletionsEncoder(completion_id="c", model="m", prompt="p")
    enc.sync(OutputState(prompt_tokens=0, completion_tokens=0))
    assert enc.prompt_tokens == 0
