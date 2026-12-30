"""One classification of a failure; each protocol owns only its envelope table.

``classify(exc)`` answers what went wrong (an HTTP status, a message, a retry hint); the encoders
turn that into their dialect (``google_error`` here; the OpenAI / Anthropic / Ollama envelopes
read the same answer).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ErrorInfo:
    status: int
    message: str
    retryable: bool = False
    # what went wrong, for the envelope tables: prompt_too_long | memory_limit | memory_oom | oom |
    # engine | internal | other (an HTTPException / validation: the status and message speak
    # for themselves)
    kind: str = "other"
    # the memory gate's numbers for a prompt that does not fit
    prompt_tokens: int = 0
    fits_tokens: int = 0


def _detail_text(detail: object) -> str:
    if isinstance(detail, dict):
        err = detail.get("error", detail)
        if isinstance(err, dict):
            return str(err.get("message") or err)
        return str(err)
    return str(detail)


def classify(exc: BaseException) -> ErrorInfo:
    """The status and message a client should see for ``exc``."""
    from fastapi import HTTPException

    from yunshu_engine.exceptions import EngineStoppedError, OutOfMemoryError
    from yunshu_engine.memory_admission import (
        MemoryAdmissionError,
        MemoryBusyError,
        OtherModelMemoryError,
        PromptTooLongError,
    )

    from ..error_envelope import EngineStreamError

    if isinstance(exc, HTTPException):
        return ErrorInfo(
            exc.status_code, _detail_text(exc.detail), exc.status_code in (429, 503)
        )
    if isinstance(exc, PromptTooLongError):
        return ErrorInfo(
            400,
            f"prompt is too long: {exc.prompt_tokens} tokens > {exc.fits_tokens} maximum",
            kind="prompt_too_long",
            prompt_tokens=exc.prompt_tokens,
            fits_tokens=exc.fits_tokens,
        )
    if isinstance(exc, EngineStoppedError):
        return ErrorInfo(503, str(exc), True, kind="engine_stopped")
    if isinstance(exc, OtherModelMemoryError):
        message = f"Request refused, it cannot fit in memory: {exc}"
        if caller_is_admin():
            message = (
                "Request refused, it cannot fit in memory: another loaded model holds "
                f"{exc.other_bytes / (1 << 30):.1f} GiB that this prompt needs; unload it "
                f"or shorten the prompt ({exc.detail})"
            )
        return ErrorInfo(507, message, kind="memory_limit")
    if isinstance(exc, MemoryBusyError):
        return ErrorInfo(503, str(exc), True, kind="memory_busy")
    if isinstance(exc, MemoryAdmissionError):
        return ErrorInfo(
            507, f"Request refused, it cannot fit in memory: {exc}", kind="memory_limit"
        )
    if isinstance(exc, OutOfMemoryError):
        # the device ran out *while this request ran*: it was admitted and its work grew past the
        # estimate, so coming back may succeed — unlike a request that never fits (507 above)
        return ErrorInfo(503, str(exc), True, kind="memory_oom")
    if isinstance(exc, MemoryError):
        return ErrorInfo(507, "Out of GPU memory", kind="oom")
    if isinstance(exc, TimeoutError):
        return ErrorInfo(504, "The request timed out", True)
    if isinstance(exc, EngineStreamError):
        if exc.code in ("memory_limit", "oom"):
            return ErrorInfo(507, str(exc), kind=exc.code)
        if exc.code == "context_length_exceeded":
            return ErrorInfo(400, str(exc))
        return ErrorInfo(500, str(exc) or "generation failed", kind="engine")
    if isinstance(exc, ValueError):
        return ErrorInfo(400, str(exc))
    return ErrorInfo(500, "Internal server error", kind="internal")


def public_failure(exc: BaseException) -> BaseException:
    """``exc`` as a non-stream body may show it: the engine's own failure text is shown on a stream
    (an error event) but never echoed on a 500 body, so an engine failure without a code is an internal error."""
    from ..error_envelope import EngineStreamError

    if isinstance(exc, EngineStreamError) and exc.code is None:
        return RuntimeError("engine failure")
    return exc


def retry_headers(exc: BaseException) -> dict[str, str]:
    """``Retry-After`` of a refusal that says when to come back."""
    seconds = getattr(exc, "retry_after_s", None)
    return {"Retry-After": str(seconds)} if seconds else {}


def caller_is_admin() -> bool:
    """Whether the request being answered may load and unload models (auth off, the local owner
    of a server with no keys, or an admin key)."""
    from yunshu_engine import settings

    from ..x_yunshu import request_state

    if settings.get_bool("YUNSHU_AUTH_DISABLED"):
        return True
    state = request_state()
    principal = state.get("principal")
    if principal is not None:
        return "admin" in principal.scopes
    return state.get("role") == "owner"


def engine_refusal(message: str) -> Exception:
    """The exception an engine error event becomes: a memory refusal keeps its memory error type, any
    other failure is an engine stream error (never a clean "stop")."""
    from yunshu_engine.context_budget import TemplateRefusalError
    from yunshu_engine.memory_admission import memory_limit_error

    from ..error_envelope import EngineStreamError

    if (
        TemplateRefusalError.prefix in message
    ):  # the template's own words about the request: the client's error
        return TemplateRefusalError(message)
    return memory_limit_error(message) or EngineStreamError(message)


# HTTP status -> google.rpc.Code name, as the Gemini API reports it in ``error.status``
GOOGLE_STATUS = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    409: "ABORTED",
    413: "INVALID_ARGUMENT",
    429: "RESOURCE_EXHAUSTED",
    499: "CANCELLED",
    500: "INTERNAL",
    501: "UNIMPLEMENTED",
    503: "UNAVAILABLE",
    504: "DEADLINE_EXCEEDED",
    507: "RESOURCE_EXHAUSTED",
}


def google_error(info: ErrorInfo) -> dict:
    """The Gemini API error body."""
    status = GOOGLE_STATUS.get(info.status) or (
        "INTERNAL" if info.status >= 500 else "INVALID_ARGUMENT"
    )
    return {"error": {"code": info.status, "message": info.message, "status": status}}


# ── OpenAI (chat, completions, Responses) ───────────────────────────────────


def openai_error(exc: BaseException) -> tuple[int, dict]:
    """``(status, body)`` of the OpenAI error envelope for ``exc``. A prompt that does not fit is
    the spec's ``context_length_exceeded`` (the memory gate's numbers stay under ``yunshu``); a
    memory refusal is a ``memory_error`` with its code; the engine's own message is shown only
    for an engine failure that already carries one, anything else is a generic 500."""
    from ..error_envelope import server_error_body
    from ..memory_refusal import openai_prompt_too_long

    info = classify(exc)
    if info.kind == "prompt_too_long":
        body = openai_prompt_too_long(exc)
        assert body is not None
        return 400, body
    if info.kind in ("memory_limit", "oom"):
        code = "memory_limit" if info.kind == "memory_limit" else "oom"
        return 507, {
            "error": {"message": info.message, "type": "memory_error", "code": code}
        }
    if info.kind in ("memory_busy", "memory_oom"):
        # what the non-stream 503 says (error_handlers.py): a client sees that a retry helps
        body = server_error_body(info.message)
        body["error"]["code"] = info.kind
        body["error"]["x_yunshu"] = {
            "reason": info.kind,
            "retry_after_s": getattr(exc, "retry_after_s", None),
        }
        return 503, body
    if info.kind == "engine":
        return 500, server_error_body(info.message)
    if info.kind == "internal":
        return 500, server_error_body()
    if info.status >= 500:
        return info.status, server_error_body(info.message)
    return info.status, {
        "error": {"message": info.message, "type": "invalid_request_error"}
    }


def openai_error_sse(exc: BaseException) -> bytes:
    """The same envelope as a terminal ``data:`` event of an OpenAI stream."""
    import json

    return f"data: {json.dumps(openai_error(exc)[1])}\n\n".encode()


# ── Anthropic ───────────────────────────────────────────────────────────────


def anthropic_error(exc: BaseException) -> tuple[int, dict]:
    """``(status, body)`` of the Anthropic error envelope for ``exc``."""
    from yunshu_engine.memory_admission import OtherModelMemoryError

    from ..memory_refusal import anthropic_prompt_too_long

    info = classify(exc)
    if info.kind == "prompt_too_long":
        body = anthropic_prompt_too_long(exc)
        assert body is not None
        return 400, body
    if info.kind in ("memory_busy", "memory_oom"):
        return 503, {
            "type": "error",
            "error": {
                "type": "overloaded_error",
                "message": info.message,
                "x_yunshu": {
                    "reason": info.kind,
                    "retry_after_s": getattr(exc, "retry_after_s", None),
                },
            },
        }
    if info.kind in ("memory_limit", "oom"):
        return 507, {
            "type": "error",
            "error": {
                "type": "overloaded_error",
                "message": info.message
                if isinstance(exc, OtherModelMemoryError)
                else "Insufficient GPU memory",
            },
        }
    if info.status == 503:
        return 503, {
            "type": "error",
            "error": {"type": "overloaded_error", "message": info.message},
        }
    if 400 <= info.status < 500:  # the request's fault: say which, never "server error"
        return info.status, {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": info.message},
        }
    return 500, {
        "type": "error",
        "error": {
            "type": "api_error",
            "message": info.message
            if info.kind == "engine" and getattr(exc, "code", None) == "server_error"
            else "Internal server error",
        },
    }


# ── Ollama ──────────────────────────────────────────────────────────────────


def ollama_error(exc: BaseException) -> tuple[int, str]:
    """``(status, message)`` for Ollama's ``{"error": message}``."""
    info = classify(exc)
    if info.kind == "prompt_too_long":
        status, body = openai_error(exc)
        return status, body["error"]["message"]
    return info.status, info.message
