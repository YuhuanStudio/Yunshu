"""Kill tests for surviving mutants in wire/encoders/chat.py (scratch, mutation triage)."""

import math
from types import SimpleNamespace

from yunshu_gateway.wire.encoders.chat import (
    ChatEncoder,
    format_chat_logprobs,
    lp_bytes,
)
from yunshu_gateway.wire.events import Event, OutputState


class _Tok:
    """byte-fallback tokenizer: id 7 is the sentencepiece byte token <0xE4>; decode gives 'T<id>'."""

    def convert_ids_to_tokens(self, tid):
        return "<0xE4>" if tid == 7 else None

    def decode(self, ids):
        return f"T{ids[0]}"


def test_lp_bytes_recovers_raw_bytes_from_token_id():
    assert lp_bytes({"token_id": 7}, "�", _Tok()) == [0xE4]


def test_format_logprobs_none_and_empty_are_none():
    assert format_chat_logprobs(None) is None
    assert format_chat_logprobs([]) is None


def test_format_logprobs_keeps_dict_entries():
    out = format_chat_logprobs([{"token": "a", "logprob": -0.5, "top_logprobs": []}])
    assert out is not None and [c["token"] for c in out["content"]] == ["a"]


def test_top_logprobs_drop_non_finite_and_keep_finite():
    entry = {
        "token": "x",
        "logprob": -0.1,
        "top_logprobs": [
            {"token": "a", "logprob": -1.0},
            {"token": "b", "logprob": -math.inf},
        ],
    }
    (c,) = format_chat_logprobs([entry])["content"]
    assert [t["token"] for t in c["top_logprobs"]] == ["a"]


def test_top_logprob_empty_token_is_decoded_from_its_token_id():
    entry = {
        "token": "x",
        "logprob": -0.1,
        "top_logprobs": [{"token": "", "logprob": -1.0, "token_id": 3}],
    }
    (c,) = format_chat_logprobs([entry], tokenizer=_Tok())["content"]
    assert c["top_logprobs"][0]["token"] == "T3"


def test_top_logprob_empty_token_without_id_does_not_crash():
    entry = {
        "token": "x",
        "logprob": -0.1,
        "top_logprobs": [{"token": "", "logprob": -1.0}],
    }
    (c,) = format_chat_logprobs([entry], tokenizer=_Tok())["content"]
    assert c["top_logprobs"][0]["token"] == ""


def test_fresh_chat_encoder_reports_zero_totals():
    enc = ChatEncoder(completion_id="c", model="m")
    assert enc.usage_numbers(OutputState()) == (0, 0, 0, 0)


def test_sync_keeps_first_known_prompt_count():
    enc = ChatEncoder(completion_id="c", model="m")
    enc.sync(OutputState(prompt_tokens=5))
    enc.sync(OutputState(prompt_tokens=0))
    assert enc.prompt_tokens == 5


def test_tool_call_without_arguments_does_not_crash_and_sends_no_args():
    enc = ChatEncoder(completion_id="c", model="m")
    ev = Event("tool_call", tool=SimpleNamespace(id="t1", name="f", arguments=None))
    chunks = enc.feed(ev, OutputState())
    assert len(chunks) == 1  # the start chunk only, no empty arguments fragment
    assert chunks[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "f"


def test_tool_start_chunk_defaults_have_no_role_and_choice_zero():
    from yunshu_gateway.wire.encoders.chat import tool_start_chunk

    chunk = tool_start_chunk("c", "m", 0, "id1", "f")
    assert "role" not in chunk["choices"][0]["delta"]
    assert chunk["choices"][0]["index"] == 0


def test_chat_encoder_defaults_no_usage_chunk_no_logprobs_choice_zero():
    enc = ChatEncoder(completion_id="c", model="m")
    st = OutputState(finish_reason="stop", completion_tokens=2, prompt_tokens=1)
    out = enc.finish(st)
    assert len(out) == 1 and out[0]["choices"][0]["index"] == 0
    lp_ev = Event(
        "text", "a", [{"token": "a", "logprob": -0.1}], False, False, False, raw="a"
    )
    (chunk,) = enc.feed(lp_ev, st)
    assert "logprobs" not in chunk["choices"][0]
