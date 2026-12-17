"""reasoning_effort goes into a chat template that supports it (Qwen3.8)."""

from types import SimpleNamespace

from yunshu_engine.engine import Engine


def _engine(template):
    eng = Engine.__new__(Engine)
    eng._tokenizer = SimpleNamespace(chat_template=template)
    eng._processor = SimpleNamespace(chat_template=None)
    return eng


def test_effort_moves_into_supporting_template():
    eng = _engine("{% set reasoning_effort = reasoning_effort|default('xhigh') %}")
    kwargs = {"reasoning_effort": "medium"}
    assert eng._template_effort_extra(kwargs) == {"reasoning_effort": "medium"}
    assert "reasoning_effort" not in kwargs  # no thinking-budget mapping later


def test_effort_from_chat_template_kwargs():
    eng = _engine("reasoning_effort")
    kwargs = {"chat_template_kwargs": {"reasoning_effort": "low"}}
    assert eng._template_effort_extra(kwargs) == {"reasoning_effort": "low"}


def test_effort_on_a_template_without_it_is_not_rendered():
    eng = _engine("{{ messages }}")
    kwargs = {"reasoning_effort": "medium"}
    assert eng._template_effort_extra(kwargs) is None


def test_yunmo_next_effort_reaches_encoder():
    from yunshu_engine.arch.yunmo_next import yunmo_next_chat

    eng = _engine(yunmo_next_chat.TEMPLATE_MARKERS)
    for effort, level in (("low", "低"), ("high", "高")):
        kwargs = {"reasoning_effort": effort}
        extra = eng._template_effort_extra(kwargs)
        assert extra == {"reasoning_effort": effort}
        prompt = yunmo_next_chat.render(
            [{"role": "user", "content": "hi"}],
            add_generation_prompt=True,
            **extra,
        )
        assert f"推理強度：{level}" in prompt
        assert prompt.endswith("<|start|>assistant<|channel|>analysis<|message|>")
    assert yunmo_next_chat.render([], add_generation_prompt=True).endswith(
        "<|start|>assistant<|channel|>final<|message|>"
    )


def test_yunmo_next_effort_beats_the_wrappers_default_thinking_false():
    from yunshu_engine.arch.yunmo_next import yunmo_next_chat

    msgs = [{"role": "user", "content": "hi"}]
    low = yunmo_next_chat.render(
        msgs, add_generation_prompt=True, enable_thinking=False, reasoning_effort="low"
    )
    assert "推理強度：低" in low and low.endswith("<|channel|>analysis<|message|>")
    off = yunmo_next_chat.render(
        msgs, add_generation_prompt=True, enable_thinking=False
    )
    assert "推理強度：無" in off and off.endswith("<|channel|>final<|message|>")
