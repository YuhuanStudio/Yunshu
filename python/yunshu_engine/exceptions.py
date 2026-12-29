from __future__ import annotations

"""Yunshu exception hierarchy .

Structured exceptions for better error handling, debugging, and recovery.
Cache corruption patterns enable automatic scheduler recovery.
"""


import builtins


class YunshuError(Exception):
    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} (details: {self.details})"
        return self.message


# ── Cache ──


class CacheError(YunshuError):
    pass


class CacheCorruptionError(CacheError):
    def __init__(
        self, message: str, request_id: str | None = None, details: dict | None = None
    ):
        super().__init__(message, details)
        self.request_id = request_id


class CacheMissError(CacheError):
    pass


class CacheStorageError(CacheError):
    def __init__(
        self, message: str, path: str | None = None, operation: str | None = None
    ):
        super().__init__(message)
        self.path = path
        self.operation = operation


# ── Scheduler ──


class SchedulerError(YunshuError):
    pass


class RequestError(SchedulerError):
    def __init__(
        self, message: str, request_id: str | None = None, details: dict | None = None
    ):
        super().__init__(message, details)
        self.request_id = request_id


class RequestNotFoundError(RequestError):
    pass


class RequestAbortedError(RequestError):
    pass


class BatchingError(SchedulerError):
    pass


# ── Model ──


class ModelError(YunshuError):
    pass


class ModelLoadError(ModelError):
    def __init__(
        self, message: str, model_name: str | None = None, details: dict | None = None
    ):
        super().__init__(message, details)
        self.model_name = model_name


class ModelInferenceError(ModelError):
    pass


class NonFiniteStateError(ModelInferenceError):
    """A recurrent (GDN) state holds inf / nan: it must never be published, restored or decoded from."""

    def __init__(self, message: str, *, tokens: int | None = None):
        super().__init__(message, {"tokens": tokens})
        self.tokens = tokens


class UnregisteredArchitectureError(ModelLoadError):
    """A checkpoint of a known architecture whose ``model_type`` the arch registry does not name."""


class TokenizerError(ModelError):
    pass


# ── Memory ──


class MemoryError(YunshuError):
    pass


# the seconds a client waits before retrying a request the device ran memory for: the same number
# MemoryLedger.RETRY_AFTER_S asks of a request held behind other work
OUT_OF_MEMORY_RETRY_S = 5


class OutOfMemoryError(builtins.MemoryError):
    """The device refused memory *while this request was being processed*: the admission estimate
    was a prediction and the run grew past it. A retry may succeed once memory is free, so the
    client is told to come back (503 + ``Retry-After``) — unlike a request that never fit
    (``MemoryAdmissionError``, 507, no prompt cures it).

    The *builtin* ``MemoryError`` (this module defines its own, different ``MemoryError``, and
    ``MemoryGuardRejectedError`` below is builtin too) so the engine's own memory predicate
    (``memory_admission.out_of_memory``, and with it ``device_failure`` and recovery) keeps
    treating it as a device failure, and so no route can answer it as an internal error."""

    def __init__(
        self,
        message: str,
        requested_bytes: int | None = None,
        available_bytes: int | None = None,
        retry_after_s: int = OUT_OF_MEMORY_RETRY_S,
    ):
        super().__init__(message)
        self.requested_bytes = requested_bytes
        self.available_bytes = available_bytes
        self.retry_after_s = retry_after_s


# ── Engine Pool ──


class EnginePoolError(YunshuError):
    pass


class ServingPausedError(EnginePoolError):
    """Serving is paused for maintenance (a measurement window): every model is unloaded and no load starts.

    The gateway keeps answering /v1/models, /health, /metrics and the console; inference gets 503 + Retry-After."""

    def __init__(self, reason: str, retry_after_s: int = 60) -> None:
        super().__init__(f"Serving is paused for maintenance ({reason}); retry later")
        self.reason = reason
        self.retry_after_s = retry_after_s


class ModelNotFoundError(EnginePoolError):
    def __init__(self, model_id: str, available: list[str]):
        self.model_id = model_id
        msg = f"Model '{model_id}' not found. Available: {', '.join(available) or '(none)'}"
        super().__init__(msg)


class ModelTooLargeError(EnginePoolError):
    def __init__(self, model_id: str, size: int, max_memory: int):
        from .utils.hardware import format_bytes

        super().__init__(
            f"Model '{model_id}' ({format_bytes(size)}) exceeds limit ({format_bytes(max_memory)})"
        )
        self.model_id = model_id


# ── API ──


class APIError(YunshuError):
    pass


class InvalidRequestError(APIError):
    def __init__(self, message: str, field: str | None = None):
        super().__init__(message)
        self.field = field


class RateLimitError(APIError):
    pass


class AuthenticationError(APIError):
    pass


# ── Cache corruption detection ──

CACHE_CORRUPTION_PATTERNS = [
    "'NoneType' object is not subscriptable",
    "'NoneType' object is not iterable",
    "BatchKVCache",
    "KVCache",
    "cache.keys",
    "cache.values",
    "'NoneType' object has no attribute",
    "not broadcastable",
    "cannot be broadcast",
    "shape mismatch",
]


def is_cache_corruption_error(error: Exception) -> bool:
    return any(p in str(error) for p in CACHE_CORRUPTION_PATTERNS)


# ── Admission ──


class MemoryGuardRejectedError(builtins.MemoryError):
    """The memory guard refused a request before it started (not enough memory for its
    prompt + decode KV). The *builtin* ``MemoryError`` (this module defines its own, different
    ``MemoryError``) so every route answers it the way it answers an out-of-memory generation
    (507 / an ``oom`` error event), never as an empty completion."""


# ── Metal live-buffer count ──

RESOURCE_COUNT_MARK = "Resource limit ("


def is_resource_count_failure(error: BaseException | str) -> bool:
    """MLX's ``[metal::malloc] Resource limit (499000) exceeded``: the process holds the Metal
    live-buffer maximum. Not a byte shortage, so freeing memory does not clear it; the server
    must restart. Answered as a 507 with that guidance, never an opaque 500."""
    text = str(error)
    return RESOURCE_COUNT_MARK in text and "metal" in text.lower()


class EngineStoppedError(RuntimeError):
    """The engine was stopped (forced unload, shutdown) while this request was queued or running: retry it (503)."""
