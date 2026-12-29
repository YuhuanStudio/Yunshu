"""A thinking budget on a text model: the load has no processor, so the template is read from the engine's tokenizer.

MiniCPM5-2B (``model_type: llama``) is served as a text model and ``engine_load`` skips the processor for one
("text does not need the processor"). A request that asks for a budget then reached
``make_forced_close_criteria`` with no tokenizer at all and raised ``AttributeError: 'NoneType' object has no
attribute 'encode'`` inside the generation step, which the gateway answered as a 500.
"""

from types import SimpleNamespace

from yunshu_engine.batch_runner import budget_tokenizer
from yunshu_engine.thinking_budget import make_forced_close_criteria

ENC = {"\n": [198], "</think>": [901], "<​think>": [900]}

TEMPLATE = (
    "{%- if '</think>' in content %}{%- set r = content.split('</think>')[0] %}{%- endif %}"
    "{{- '<​think>\\n' + r + '\\n</think>\\n\\n' + content }}"
)


class Tok:
    def __init__(self, tpl=TEMPLATE):
        self.chat_template = tpl

    def encode(self, text, add_special_tokens=False):
        return ENC[text]


def _budget(tok, processor):
    return make_forced_close_criteria(
        tok,
        processor,
        2,
        thinking_end_token="</think>",
        thinking_start_token="<​think>",
        enable_thinking=True,
        prompt_preopens_thinking=True,
    )


def test_a_text_model_still_gets_a_budget():
    """No processor, one engine tokenizer: the criteria is built and forces the template's own close."""
    crit = _budget(Tok(), None)
    assert crit.thinking_end_token_id == 901
    # the template's trailing newlines are part of the close, as for a VLM
    assert crit._forced_sequence == [198, 901]


def test_the_processor_still_wins_when_there_is_one():
    tok = Tok()
    crit = _budget(tok, SimpleNamespace(tokenizer=tok))
    assert crit.thinking_end_token_id == 901


def test_no_tokenizer_anywhere_is_refused_by_name():
    """Fail closed with the reason, not an AttributeError from inside a generation step."""
    try:
        _budget(None, None)
    except ValueError as exc:
        assert "tokenizer" in str(exc)
    else:
        raise AssertionError("a budget with no tokenizer must be refused")


def test_the_budget_tokenizer_is_the_processors_then_the_engines():
    tok = Tok()
    assert budget_tokenizer(SimpleNamespace(tokenizer=tok), None) is tok
    # a text load: no processor at all
    assert budget_tokenizer(None, tok) is tok
    assert budget_tokenizer(SimpleNamespace(tokenizer=None), tok) is tok
