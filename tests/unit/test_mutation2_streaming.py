"""Kill tests for yunshu_gateway/streaming.py survivors (hk-mut-engine). Each passes on source, fails under its mutant."""

import asyncio
import json

import pytest
from fastapi import HTTPException

from yunshu_gateway import streaming as st

# ---- extract_thinking: no model name -> think blocks, channel table, harmony, unclosed think ----


def test_plain_text_has_no_reasoning_and_no_crash():  # 103
    assert st.extract_thinking("plain answer") == ("", "plain answer")


def test_think_block_is_split_without_model():  # 103
    assert st.extract_thinking("<think>a</think>b") == ("a", "b")


def test_channel_table_returns_reasoning_then_content():  # 105, 106
    assert st.extract_thinking("<start_think>r</end_think>c") == ("r", "c")


def test_harmony_markers_without_model_return_reasoning_then_content():  # 107
    assert st.extract_thinking("[REASONING]r[/REASONING]c") == ("r", "c")


def test_model_parser_is_used_for_a_non_generic_family():  # 104
    # gemma4 text form only the model's own parser reads; the channel table does not know it
    assert st.extract_thinking("<|channel>thought\nr<channel|>c", "gemma-4-x") == (
        "r",
        "c",
    )


def test_unclosed_think_with_complete_tool_call_keeps_the_call_out_of_reasoning():  # 109, 110
    thinking, content = st.extract_thinking(
        '<think>plan <tool_call>{"name":"x"}</tool_call>'
    )
    assert thinking == "plan"
    assert content == '<tool_call>{"name":"x"}</tool_call>'


# ---- format_openai_chunk: role-only chunk content ----


def test_role_chunk_with_content_keeps_the_content():  # 114
    frame = st.format_openai_chunk("c1", "m", "hi", include_role=True)
    delta = json.loads(frame[len("data: ") :])["choices"][0]["delta"]
    assert delta["content"] == "hi"
    assert delta["role"] == "assistant"


def test_role_only_chunk_has_null_content():
    frame = st.format_openai_chunk("c1", "m", "", include_role=True)
    delta = json.loads(frame[len("data: ") :])["choices"][0]["delta"]
    assert delta["content"] is None


def test_plain_empty_chunk_keeps_empty_string_content():  # 115
    frame = st.format_openai_chunk("c1", "m", "")
    delta = json.loads(frame[len("data: ") :])["choices"][0]["delta"]
    assert delta["content"] == ""


# ---- abandon_on_disconnect ----


class _Req:
    def __init__(self, gone=False, body_exc=None):
        self.scope = {}
        self._gone = gone
        self._body_exc = body_exc
        self.body_calls = 0

    async def is_disconnected(self):
        return self._gone

    async def body(self):
        self.body_calls += 1
        if self._body_exc is not None:
            raise self._body_exc
        return b""


async def _ok(*args, **kwargs):
    return "ok"


async def _slow(*args, **kwargs):
    await asyncio.sleep(5)
    return "late"


def _run(coro):
    return asyncio.run(coro)


def test_guarded_handler_returns_its_result_with_keyword_request():  # 118, 121, 122, 124
    guarded = st.abandon_on_disconnect(_ok)
    assert _run(guarded(request=_Req())) == "ok"


def test_guarded_handler_finds_a_positional_request():  # 119, 120, 121
    guarded = st.abandon_on_disconnect(_ok)
    assert _run(guarded(_Req())) == "ok"


def test_guarded_handler_positional_request_that_disconnects_is_499():  # 120
    guarded = st.abandon_on_disconnect(_slow)
    with pytest.raises(HTTPException) as exc:
        _run(guarded(_Req(gone=True)))
    assert exc.value.status_code == 499


def test_guarded_handler_keyword_request_that_disconnects_is_499():  # 118, 124, 125
    guarded = st.abandon_on_disconnect(_slow)
    with pytest.raises(HTTPException) as exc:
        _run(guarded(request=_Req(gone=True)))
    assert exc.value.status_code == 499


def test_body_read_failure_is_499_not_500():  # 123
    guarded = st.abandon_on_disconnect(_ok)
    req = _Req(body_exc=RuntimeError("upload dropped"))
    with pytest.raises(HTTPException) as exc:
        _run(guarded(request=req))
    assert exc.value.status_code == 499
    assert req.body_calls == 1
