"""A prompt the memory gate refuses reaches each dialect as its context overflow, so agents compact;
a shortage caused by other models or requests is a retryable 503, never "too long"."""

from __future__ import annotations

import pytest

from yunshu_engine.memory_admission import (
    ESTIMATE_MARGIN,
    MemoryAdmissionError,
    MemoryBusyError,
    OtherModelMemoryError,
    PromptTooLongError,
    memory_limit_error,
    prompt_refusal,
    refusal_text,
)
from yunshu_engine.request import RequestOutput

from .faults.conftest import make_app  # noqa: F401
from .faults.harness import FakeEngine, asgi_call, request_for, running_app


class _RefusingEngine(FakeEngine):
    """Reports the refusal the way the engine does: as text on the output stream."""

    def __init__(self, exc):
        super().__init__()
        self._exc = exc

    async def _run_inner(self, kwargs):
        yield RequestOutput(
            request_id="r",
            new_text="",
            finish_reason="error",
            finished=True,
            prompt_tokens=9000,
            completion_tokens=0,
            current_state="normal",
            error=refusal_text(self._exc),
        )


TOO_LONG = PromptTooLongError(9000, 4000, "needs 9.00 GiB")
BUSY = MemoryBusyError("other models hold the memory; retry in 5 s", 5)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
async def test_prompt_too_long_reaches_the_client(make_app, dialect, stream):  # noqa: F811
    app = make_app(_RefusingEngine(TOO_LONG))
    path, body = request_for(dialect, stream)
    async with running_app(app):
        r = await asgi_call(app, "POST", path, body)
    assert r.status == (200 if stream else 400), r.text
    assert (
        "prompt is too long: 9000 tokens > 4000 maximum" in r.text
        if dialect == "anthropic"
        else "context_length_exceeded" in r.text
    ), r.text
    assert "[prompt_too_long]" not in r.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
async def test_a_busy_refusal_is_retryable_and_not_too_long(make_app, dialect, stream):  # noqa: F811
    app = make_app(_RefusingEngine(BUSY))
    path, body = request_for(dialect, stream)
    async with running_app(app):
        r = await asgi_call(app, "POST", path, body)
    assert "context_length_exceeded" not in r.text
    assert "too long" not in r.text and "[memory_busy]" not in r.text
    if not stream:
        assert r.status == 503, r.text
        assert r.headers["retry-after"] == "5"


class _Gate:
    """1 byte per token: a prompt of n tokens with max_tokens m needs (n + m) * margin."""

    def max_prompt_tokens(self, prompt_tokens, max_tokens, limit_bytes):
        fits = int(limit_bytes / (1 + ESTIMATE_MARGIN)) - max_tokens
        return max(0, min(fits, prompt_tokens - 1))


@pytest.mark.parametrize(
    ("prompt", "max_tokens", "limit", "others", "running", "needed", "kind"),
    [
        (9000, 100, 5000, 0, True, None, PromptTooLongError),
        (9000, 100, 5000, 1000, True, None, PromptTooLongError),  # too long even alone
        (9000, 100, 5000, 20000, True, None, MemoryBusyError),  # others are running
        # ... a model that only stays loaded: retrying would never help
        (9000, 100, 5000, 20000, False, None, OtherModelMemoryError),
        # billed less than the full estimate (no flush copy): alone it is admitted
        (9000, 100, 5000, 2000, True, 6000, MemoryBusyError),
        (100, 90000, 5000, 0, True, None, MemoryAdmissionError),  # no prompt cures it
    ],
)
def test_what_a_refusal_says(prompt, max_tokens, limit, others, running, needed, kind):
    exc = prompt_refusal(
        _Gate(),
        prompt,
        max_tokens,
        limit,
        others,
        "needs more",
        needed_bytes=needed,
        other_running=running,
    )
    assert type(exc) is kind, exc
    back = memory_limit_error(refusal_text(exc))
    assert type(back) is kind


@pytest.mark.parametrize("admin", [False, True])
def test_only_who_may_unload_is_told_about_the_other_model(monkeypatch, admin):
    from yunshu_gateway.wire import errors

    monkeypatch.setattr(errors, "caller_is_admin", lambda: admin)
    exc = memory_limit_error(
        refusal_text(OtherModelMemoryError(20 << 30, "needs more"))
    )
    for status, body in (errors.openai_error(exc), errors.anthropic_error(exc)):
        message = body["error"]["message"]
        assert status == 507
        assert ("another loaded model" in message) is admin
        assert ("20.0 GiB" in message) is admin


def test_a_stream_ended_by_busy_memory_says_that_a_retry_helps():
    """The terminal event of an OpenAI stream carries the code of the plain 503."""
    import json

    from yunshu_engine.memory_admission import MemoryBusyError
    from yunshu_gateway.wire.errors import openai_error, openai_error_sse

    exc = MemoryBusyError("a background reply gave its memory back", 7)
    status, body = openai_error(exc)
    assert status == 503 and body["error"]["code"] == "memory_busy"
    event = json.loads(openai_error_sse(exc).decode().removeprefix("data: "))
    assert event["error"]["x_yunshu"] == {"reason": "memory_busy", "retry_after_s": 7}


def test_anthropic_busy_error_includes_retry_delay():
    from yunshu_engine.memory_admission import MemoryBusyError
    from yunshu_gateway.wire.errors import anthropic_error

    exc = MemoryBusyError("busy", 7)
    status, body = anthropic_error(exc)
    assert status == 503
    assert body["error"]["type"] == "overloaded_error"
    assert body["error"]["x_yunshu"] == {"reason": "memory_busy", "retry_after_s": 7}
