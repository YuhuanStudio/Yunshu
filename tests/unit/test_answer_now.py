"""answer_now: thinking off at the generation prompt only, the rest of the prompt rendered as the default mode."""

from __future__ import annotations

from yunshu_engine import answer_now


def qwen_like(messages, enable_thinking=None, add_generation_prompt=False, **_):
    """A template whose system message depends on enable_thinking (Qwen3.8's reasoning-effort line)."""
    out = ""
    if enable_thinking is None or enable_thinking is True:
        out += "<sys>effort xhigh</sys>"
    for m in messages:
        out += f"<{m['role']}>{m['content']}</{m['role']}>"
    if add_generation_prompt:
        out += "<a><think></think>" if enable_thinking is False else "<a><think>"
    return out


MSGS = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]


def test_prefix_equals_the_thinking_conversation():
    warm = qwen_like(MSGS, add_generation_prompt=True)
    flag = {"prefix_thinking": None}
    now = answer_now.render(
        lambda **kw: qwen_like(MSGS, **kw), {"tokenize": False}, flag
    )
    shared = warm[: warm.rindex("<a>")]
    assert now.startswith(shared)
    assert now.endswith("<a><think></think>")
    # the plain thinking-off render shares nothing with the warm prompt
    off = qwen_like(MSGS, enable_thinking=False, add_generation_prompt=True)
    assert not off.startswith(shared)


def test_resolve_and_split():
    extra, thinking = answer_now.resolve({answer_now.KEY: True}, False, None)
    assert thinking is False and extra == {answer_now.KEY: {"prefix_thinking": None}}
    rest, flag = answer_now.split({**extra, "tools": []})
    assert rest == {"tools": []} and flag == {"prefix_thinking": None}
    assert answer_now.resolve(None, True) == (None, True)
    assert answer_now.split(None) == (None, None)


def test_prefill_ends_the_prompt():
    flag = {"prefix_thinking": None, "prefill": "Summary:\n"}
    now = answer_now.render(
        lambda **kw: qwen_like(MSGS, **kw), {"tokenize": False}, flag
    )
    assert now.endswith("<a><think></think>Summary:\n")


def test_resolve_keeps_the_prefill():
    extra, thinking = answer_now.resolve(
        {answer_now.KEY: {"prefill": "S"}}, False, True
    )
    assert thinking is False
    assert extra == {answer_now.KEY: {"prefill": "S", "prefix_thinking": True}}


def test_request_extra_bans_the_think_opener():
    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    eng._reasoning_markers_cache = (7, 8, "<think>", "</think>", False)
    kwargs = {
        "chat_template_kwargs": {answer_now.KEY: {"prefill": "S"}},
        "suppress_tokens": [3],
    }
    extra = eng._request_template_extra(kwargs)
    assert extra == {answer_now.KEY: {"prefill": "S"}}
    assert kwargs["suppress_tokens"] == [3, 7]
    plain = {}
    assert eng._request_template_extra(plain) is None and "suppress_tokens" not in plain
