"""Typing-only contracts for the engine surface the gateway uses.

``Engine`` satisfies all of them; they are structural (``typing.Protocol``), add no behaviour and
are never instantiated. A gateway helper that only needs part of the engine annotates against the
smallest protocol instead of the concrete class, and ``tests/unit/test_engine_protocols.py`` keeps
every member in step with ``Engine`` (name, async-ness, parameter names).

* ``EngineIdentity``   - which model this is and whether it is resident
* ``ResidentModel``    - what the ModelManager keeps resident: load (``start``), unload (``stop``), in-flight
  probe and ``needs_kv``; the two lifecycle idioms (``Engine`` / ``LoadMixin`` and ``ModalityEngine``, which
  ``DecisionEngine`` is too) conform, ``OmniEngine`` and ``TextEmbedder`` are not resident models (they borrow a
  served engine's weights)
* ``EngineLifecycle``  - start / stop / in-flight probe (the ``ResidentModel`` minus residency data)
* ``EngineGeneration`` - generate / generate_stream (the chat, completions, responses and
  anthropic routers' calls)
* ``EnginePromptTools`` - template rendering, token counting and native tool support
* ``EngineStatsSource`` - the stats / cache snapshots the monitoring routes read
* ``GatewayEngine``    - all of the above
* ``ModelPool``        - the ``ModelManager`` surface the gateway uses (``registry.model_manager``)
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from .model_manager import EngineConfig, ModelEntry, ModelType
    from .request import RequestOutput


@runtime_checkable
class EngineIdentity(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def is_loaded(self) -> bool: ...

    @property
    def has_vision(self) -> bool: ...

    def resolve_model_id(self, model_id: str) -> bool: ...


@runtime_checkable
class EngineLifecycle(Protocol):
    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    def has_active_requests(self) -> bool: ...


@runtime_checkable
class ResidentModel(Protocol):
    """What the ModelManager needs from any engine it keeps resident: ``start`` loads it, ``stop`` unloads it,
    an honest "is a request in flight" probe (a non-forced unload and LRU eviction only act on an engine that
    proves idle), and ``needs_kv`` (True when it keeps a KV cache beside its weights; the same fact as
    ``ModelType.needs_kv``, which the load-time check reads before an engine exists). A contract, not a base
    class."""

    @property
    def is_loaded(self) -> bool: ...

    needs_kv: bool

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    def has_active_requests(self) -> bool: ...


@runtime_checkable
class EngineGeneration(Protocol):
    async def generate(
        self,
        prompt: list[dict] | None = None,
        messages: list[dict] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        seed: int | None = None,
        repetition_penalty: float = 1.0,
        stop: list[str] | None = None,
        enable_thinking: bool | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]: ...

    def generate_stream(
        self,
        prompt: Any = None,
        messages: Any = None,
        cancel_event: Any = None,
        orphan_key: Any = ...,
        **kwargs: Any,
    ) -> AsyncIterator[RequestOutput]: ...


@runtime_checkable
class EnginePromptTools(Protocol):
    def supports_native_tools(self) -> bool: ...

    def count_prompt_tokens(self, messages: list[dict]) -> int: ...

    def template_messages(self, messages: list[dict]) -> list[dict]: ...

    def context_limit(self) -> int: ...


@runtime_checkable
class EngineStatsSource(Protocol):
    def get_stats(self) -> dict: ...

    def get_kv_cache_stats(self) -> dict: ...


@runtime_checkable
class GatewayEngine(
    EngineIdentity,
    EngineLifecycle,
    EngineGeneration,
    EnginePromptTools,
    EngineStatsSource,
    Protocol,
):
    """The whole surface the OpenAI / Anthropic routers rely on."""


@runtime_checkable
class ModelPool(Protocol):
    """What the gateway calls on ``registry.model_manager``: resolve, lease / load, list, unload, keep-alive.
    ``ModelManager`` satisfies it; the manager itself keeps its engines behind ``ResidentModel``."""

    def register_model(
        self,
        model_id: str,
        model_path: str,
        estimated_bytes: int = 0,
        pinned: bool = False,
        model_type: ModelType | None = None,
    ) -> None: ...

    def unregister_model(self, model_id: str) -> bool: ...

    def resolve_model_id(self, model_id: str) -> str | None: ...

    def get_entry(self, model_id: str) -> ModelEntry | None: ...

    def list_entries(self) -> list[ModelEntry]: ...

    def list_models(self) -> list[dict]: ...

    async def get_engine(
        self, model_id: str, engine_config: EngineConfig | None = None
    ) -> Any: ...

    def cancel_load(self, model_id: str) -> bool: ...

    def hold_loaded(self, entry: Any) -> bool: ...

    def hold_only(self, entries: list[Any]) -> None: ...

    def session_shortfall(self) -> int: ...

    @staticmethod
    def taken_from(entry: Any) -> dict[str, Any] | None: ...

    def expected_back_s(self, entry: Any) -> float: ...

    def note_reply(self, model: str, prompt_tokens: int, *, goes_on: bool) -> None: ...

    async def unload_model(self, model_id: str, force: bool = False) -> bool: ...

    def set_keep_alive(self, model_id: str, seconds: float | None) -> bool: ...

    def effective_keep_alive(self, entry: ModelEntry) -> float | None: ...

    def expires_in(self, entry: ModelEntry) -> float | None: ...

    def fit_check(self, model_id: str) -> dict: ...

    def console_impact(self, model_id: str) -> dict: ...

    async def sweep_loop(self, poll_s: float = 2.0) -> None: ...

    async def shutdown(self) -> None: ...
