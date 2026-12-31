"""A request with no thinking switch must render the template's own default.

mlx-lm's TokenizerWrapper fills an absent ``enable_thinking`` with True for any template that mentions <think>,
so the Qwen3.5 0.8B / 2B templates (closed unless asked) opened the think block and answered in reasoning_content
(2B card_vs_measured reasoning_default_on, job 1122-090448-00-rel6-2b-template-default)."""

from types import SimpleNamespace

from yunshu_engine.engine import Engine

OFF_BY_DEFAULT = (
    "{%- if enable_thinking is defined and enable_thinking is true %}<think>\n"
    "{%- else %}<think>\n\n</think>\n\n{%- endif %}"
)
ON_BY_DEFAULT = (
    "{%- if enable_thinking is undefined or enable_thinking is true %}<think>\n"
    "{%- else %}<think>\n\n</think>\n\n{%- endif %}"
)


def _engine(template):
    e = object.__new__(Engine)
    e._config = {"model_type": "qwen3_5"}
    e._model_path = "qwen3.5-2b"
    e._tokenizer = SimpleNamespace(chat_template=template)
    e._processor = None
    return e


def test_template_closed_by_default_resolves_false():
    assert _engine(OFF_BY_DEFAULT)._default_enable_thinking(None) is False


def test_template_open_by_default_resolves_true():
    assert _engine(ON_BY_DEFAULT)._default_enable_thinking(None) is True


def test_no_toggle_template_is_left_alone():
    assert _engine("plain {{ messages }}")._default_enable_thinking(None) is None


def test_an_effort_is_the_switch_of_a_template_without_efforts():
    """MiniCPM-o 5.5 (12-31): reasoning_effort "high" was ignored, and the model answered without a thought."""
    off, on = _engine(OFF_BY_DEFAULT), _engine(ON_BY_DEFAULT)
    high = {"reasoning_effort": "high"}
    assert off._effort_as_switch(None, high) is True
    assert off._effort_as_switch(None, {"chat_template_kwargs": high}) is True
    assert off._effort_as_switch(False, high) is False  # the request's own switch wins
    assert off._effort_as_switch(None, {}) is None
    assert on._effort_as_switch(None, high) is None  # open by itself
    off._template_has_effort = True  # the template is given the effort
    assert off._effort_as_switch(None, high) is None
