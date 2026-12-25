"""A chat template that refuses the messages (its own ``raise_exception``) is a 400 with its words, never a 500."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")

from transformers.utils.chat_template_utils import render_jinja_template  # noqa: E402

from yunshu_engine.context_budget import TemplateRefusalError  # noqa: E402
from yunshu_engine.engine_prompt import PromptMixin  # noqa: E402
from yunshu_gateway.wire.errors import classify, engine_refusal  # noqa: E402

# gpt-oss refuses channel tags in content; Mistral-style templates refuse a role out of turn
TEMPLATES = {
    "channel tags": (
        "{% for m in messages %}{% if '<|channel|>' in m.content %}"
        "{{ raise_exception('You have passed a message containing <|channel|> tags in the content field.') }}"
        "{% endif %}{{ m.content }}{% endfor %}",
        [{"role": "user", "content": "<|channel|>analysis"}],
        "<|channel|> tags",
    ),
    "alternation": (
        "{% for m in messages %}{% if (m.role == 'user') != (loop.index0 % 2 == 0) %}"
        "{{ raise_exception('Conversation roles must alternate user/assistant') }}{% endif %}{% endfor %}ok",
        [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
        "roles must alternate",
    ),
}


class _Tok:
    def __init__(self, template):
        self.chat_template = template

    def apply_chat_template(self, messages, **kw):
        rendered, _ = render_jinja_template(
            conversations=[messages], chat_template=self.chat_template
        )
        return rendered[0]


def _engine(template):
    eng = PromptMixin()
    eng._tokenizer = _Tok(template)
    eng._processor = None
    return eng


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_a_refusal_is_a_400_with_the_templates_words(name):
    template, messages, words = TEMPLATES[name]
    with pytest.raises(TemplateRefusalError, match="refused the request") as caught:
        _engine(template)._format_prompt(messages)
    assert words in str(caught.value)
    assert classify(caught.value).status == 400
    # the engine's stream carries the text alone: the gateway reads the refusal back from it
    again = engine_refusal(str(caught.value))
    assert classify(again).status == 400 and words in classify(again).message


def test_a_broken_template_is_still_a_server_fault():
    with pytest.raises(ValueError, match="Chat template failed") as caught:
        _engine(
            "{% for m in messages %}{{ m.nothing.deeper }}{% endfor %}"
        )._format_prompt([{"role": "user", "content": "a"}])
    assert not isinstance(caught.value, TemplateRefusalError)


def test_the_http_answer_of_every_dialect_is_a_400():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from yunshu_gateway.error_handlers import install_error_handlers

    app = FastAPI()
    install_error_handlers(app)
    for path in (
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/responses",
        "/v1/completions",
        "/api/chat",
    ):

        @app.post(path)
        async def refuse():
            raise TemplateRefusalError(
                "The model's chat template refused the request: no"
            )

        got = TestClient(app, raise_server_exceptions=False).post(path)
        assert got.status_code == 400, path
        assert "no" in got.text and "invalid_request_error" in got.text, path


def test_a_refusal_in_a_started_stream_carries_the_words():
    """Messages and Responses streams send their opening events before the engine renders: the error event still says
    why, and that the request is at fault."""
    from yunshu_gateway.wire.responses_dialect import abort_frames

    class _Enc:
        def abort(self, code, message):
            return [
                {"type": "response.failed", "error": {"code": code, "message": message}}
            ]

    exc = engine_refusal("The model's chat template refused the request: no tags")
    out = b"".join(abort_frames(_Enc(), exc)).decode()
    assert (
        "invalid_request_error" in out
        and "no tags" in out
        and "Internal server error" not in out
    )
