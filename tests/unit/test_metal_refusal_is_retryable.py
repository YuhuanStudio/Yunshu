"""A Metal refusal *during* a request is the device running out, not the request being wrong:
every dialect answers it 503 with ``Retry-After``, and the rows beside it go on.

The engine already calls these failures memory refusals (``out_of_memory``), but only two spellings
were converted on the way out, so an allocation refusal reached the client as an opaque 500.
"""

from __future__ import annotations

import pytest

from yunshu_engine.exceptions import OutOfMemoryError, is_resource_count_failure
from yunshu_engine.memory_admission import (
    MemoryAdmissionError,
    memory_limit_error,
    metal_oom_refusal,
    out_of_memory,
    refusal_text,
)
from yunshu_engine.request import RequestOutput
from yunshu_gateway.wire.errors import classify

from .faults.conftest import make_app  # noqa: F401
from .faults.harness import FakeEngine, asgi_call, request_for, running_app

# what MLX raises when the device has no memory left (the prefix is the plain one)
UNABLE_TO_ALLOCATE = "[malloc] Unable to allocate 4096 bytes."
# one array above the device's largest buffer: a retry never helps
TOO_LARGE = (
    "[metal::malloc] Attempting to allocate 99 bytes which is greater than the maximum "
    "allowed buffer size of 9 bytes."
)
# the live-buffer maximum is a different failure: freeing memory does not clear it
LIVE_BUFFER = "[metal::malloc] Resource limit (499000) exceeded."

SHORTAGE = [
    pytest.param(
        RuntimeError("[metal::malloc] Unable to allocate 1 bytes"), id="metal"
    ),
    pytest.param(RuntimeError(UNABLE_TO_ALLOCATE), id="unable"),
    pytest.param(MemoryError("Out of GPU memory"), id="builtin"),  # noqa: F821
]


def published(exc: BaseException) -> str:
    """The engine error string a failed request publishes (``engine_generate``'s boundary)."""
    from yunshu_engine.memory_admission import is_memory_refusal

    conv = metal_oom_refusal(exc) or exc
    return refusal_text(conv) if is_memory_refusal(conv) else str(conv)


class _RefusingEngine(FakeEngine):
    """Reports a refusal the way the engine does: as text on the output stream."""

    def __init__(self, text: str):
        super().__init__()
        self._text = text

    async def _run_inner(self, kwargs):
        yield RequestOutput(
            request_id="r",
            new_text="",
            finish_reason="error",
            finished=True,
            prompt_tokens=9000,
            completion_tokens=0,
            current_state="normal",
            error=self._text,
        )


class _OneRefusal(FakeEngine):
    """Refuses the first request and answers the ones after it, like the rows beside a failed row."""

    def __init__(self, text: str):
        super().__init__()
        self._text = text
        self._seen = 0

    async def _run_inner(self, kwargs):
        self._seen += 1
        if self._seen == 1:
            yield RequestOutput(
                request_id="r",
                new_text="",
                finish_reason="error",
                finished=True,
                prompt_tokens=7,
                completion_tokens=0,
                current_state="normal",
                error=self._text,
            )
            return
        async for out in super()._run_inner(kwargs):
            yield out


# ── the conversion the engine owes the client ───────────────────────────────


@pytest.mark.parametrize("exc", SHORTAGE)
def test_every_spelling_the_engine_calls_a_shortage_is_converted(exc):
    assert out_of_memory(exc), exc
    refusal = metal_oom_refusal(exc)
    assert isinstance(refusal, OutOfMemoryError), refusal
    assert out_of_memory(refusal), "the refusal must stay a memory failure for recovery"
    assert refusal.retry_after_s > 0


@pytest.mark.parametrize("exc", SHORTAGE)
def test_the_refusal_survives_the_text_boundary(exc):
    """The engine publishes failures as text; the gateway rebuilds them from that text."""
    back = memory_limit_error(published(exc))
    assert isinstance(back, OutOfMemoryError), back
    assert back.retry_after_s > 0


def test_an_array_above_the_largest_buffer_is_refused_for_good():
    exc = RuntimeError(TOO_LARGE)
    assert out_of_memory(exc)
    back = memory_limit_error(published(exc))
    assert isinstance(back, MemoryAdmissionError), back
    info = classify(back)
    assert (info.status, info.retryable) == (507, False), info


def test_the_live_buffer_limit_is_not_a_retry():
    """Restarting clears it, retrying never does: it keeps its own 507."""
    exc = RuntimeError(LIVE_BUFFER)
    assert is_resource_count_failure(exc)
    assert metal_oom_refusal(exc) is None


# ── through the real app, every dialect ─────────────────────────────────────


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
async def test_a_device_refusal_is_a_retryable_503(make_app, dialect, stream):  # noqa: F811
    app = make_app(_RefusingEngine(published(RuntimeError(UNABLE_TO_ALLOCATE))))
    path, body = request_for(dialect, stream)
    async with running_app(app):
        r = await asgi_call(app, "POST", path, body)
    assert "Internal server error" not in r.text, r.text
    assert "[metal::" not in r.text and "[memory_oom]" not in r.text, r.text
    assert "too long" not in r.text, r.text
    if not stream:
        assert r.status == 503, r.text
        assert r.headers["retry-after"] == "5", r.text
    else:
        import json

        from .faults.harness import assert_one_terminal, error_obj, parse_sse

        terminal = assert_one_terminal(dialect, r.text)
        assert terminal in ("error", "response.failed"), terminal
        payload = next(
            json.loads(d)
            for _, d in parse_sse(r.text)
            if d != "[DONE]" and '"error"' in d and "choices" not in d
        )
        if dialect == "responses":
            # its ``response.failed`` error object is a code and a message and nothing else: the
            # code is what tells a client that coming back helps
            err = payload["response"]["error"]
            assert err["code"] == "memory_oom", err
            assert "memory" in err["message"], err
        else:
            err = error_obj(dialect, payload)
            assert err["x_yunshu"] == {"reason": "memory_oom", "retry_after_s": 5}, err


async def test_the_rows_beside_a_refusal_go_on(make_app):  # noqa: F811
    app = make_app(_OneRefusal(published(RuntimeError(UNABLE_TO_ALLOCATE))))
    path, body = request_for("openai", False)
    async with running_app(app, warm=False):
        first = await asgi_call(app, "POST", path, body)
        second = await asgi_call(app, "POST", path, body)
    assert first.status == 503, first.text
    assert second.status == 200, second.text
    assert "Hello" in second.text
