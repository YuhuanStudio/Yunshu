"""The ``cache_salt`` request field: it reaches the engine from every generation API, and a row under another salt
restores nothing (B-281)."""

import types

import pytest

from yunshu_gateway.wire.parsers import anthropic, completions, openai_chat, responses
from yunshu_gateway.wire.request import to_engine_kwargs


@pytest.mark.parametrize(
    ("module", "model", "body"),
    [
        (
            openai_chat,
            openai_chat.ChatCompletionRequest,
            {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        ),
        (completions, completions.CompletionRequest, {"model": "m", "prompt": "hi"}),
    ],
)
def test_the_salt_reaches_the_engine_kwargs(module, model, body):
    kw = to_engine_kwargs(module.parse(model(**body, cache_salt="tenant-a")))
    assert kw["cache_salt"] == "tenant-a"
    assert "cache_salt" not in to_engine_kwargs(module.parse(model(**body)))


def test_every_generation_request_has_the_field():
    for model in (
        openai_chat.ChatCompletionRequest,
        completions.CompletionRequest,
        responses.ResponsesRequest,
        anthropic.AnthropicMessagesRequest,
    ):
        assert "cache_salt" in model.model_fields, model.__name__


def test_the_row_salt_differs_by_cache_salt():
    pytest.importorskip("mlx.core")
    from yunshu_engine.batch_runner import BatchRunner

    runner = types.SimpleNamespace(apc_semantic_hash=7)

    def salt(value):
        job = types.SimpleNamespace(
            salt=None,
            prompt_kwargs=None,
            adapter=None,
            cache_salt=value,
            cache_plan=None,
        )
        return BatchRunner._driver_extra_hash(runner, job)

    assert salt(None) == 7  # unsalted keys are the ones written before
    assert len({salt(None), salt("a"), salt("b")}) == 3
    assert salt("a") == salt("a")
