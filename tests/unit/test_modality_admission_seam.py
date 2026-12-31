"""Every public async entry point of a non-LLM engine passes the memory ledger seam (admission + GPU-busy for idle return)."""

from __future__ import annotations

import asyncio
import inspect

import pytest

from yunshu_engine.active_tracking import ActiveRequestMixin, tracks_active
from yunshu_engine.memory_ledger import get_ledger
from yunshu_engine.modality_engine import ModalityEngine

# Public coroutines that only call a decorated entry point of the same engine (admitted there, once) or refuse.
DELEGATES = {
    "TTSEngine.prepare_language",  # a download on a worker thread, no model memory
    "GemmaEmbeddingEngine.embed",  # -> embed_with_usage
    "GemmaEmbeddingEngine.rerank",  # raises NotImplementedError
    "TextScoringEngine.rerank",  # -> score_pairs
    "Qwen21ImageEngine.generate",  # -> generate_image (tracked)
    "Qwen21ImageEngine.generate_image_stream",  # raises NotImplementedError
    "Qwen21ImageEngine.generate_controlled_image",  # raises NotImplementedError
    "Qwen21ImageEngine.inpaint",  # raises NotImplementedError
    "MfluxImageEngine.generate",  # -> generate_image (tracked)
    "MfluxImageEngine.generate_image_stream",  # raises NotImplementedError
    "MfluxImageEngine.generate_controlled_image",  # refuses
    "MfluxImageEngine.inpaint",  # refuses
}
LIFECYCLE = {"start", "stop", "run_on_mlx"}


def _engines() -> list[type]:
    import importlib

    for mod in (
        "image_engine",
        "qwen21_image_engine",
        "mflux_image_engine",
        "tts_engine",
        "asr_engine",
        "vl_embedding_engine",
        "gemma_embedding_engine",
        "scoring_engine",
        "ocr_engine",
    ):
        importlib.import_module(f"yunshu_engine.{mod}")
    seen: list[type] = []
    stack = list(ModalityEngine.__subclasses__())
    while stack:
        cls = stack.pop()
        seen.append(cls)
        stack.extend(cls.__subclasses__())
    return [c for c in seen if c.__module__.startswith("yunshu_engine.")]


def _public_coroutines(cls: type):
    for name, member in vars(cls).items():
        fn = inspect.unwrap(member) if callable(member) else None
        if name.startswith("_") or name in LIFECYCLE or fn is None:
            continue
        if inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn):
            yield name, member


def test_every_public_entry_point_of_a_modality_engine_admits():
    missing = []
    for cls in _engines():
        for name, member in _public_coroutines(cls):
            if (
                getattr(member, "admits", False)
                or f"{cls.__name__}.{name}" in DELEGATES
            ):
                continue
            missing.append(f"{cls.__name__}.{name}")
    assert not missing, (
        f"public coroutines that skip the ledger seam (decorate with tracks_active / tracks_active_gen, or list "
        f"a pure delegate in DELEGATES): {sorted(missing)}"
    )


class _Probe(ActiveRequestMixin):
    model_name = "probe"

    def __init__(self, estimate: int) -> None:
        self.estimate = estimate
        self.seen: list[tuple[str, dict]] = []

    def workspace_bytes(self, entry, params):
        self.seen.append((entry, params))
        return self.estimate

    @tracks_active
    async def outer(self, width: int, height: int = 1):
        leases = get_ledger().total("workspace")
        await self.inner(width)
        return leases

    @tracks_active
    async def inner(self, width: int):
        return get_ledger().total("workspace")


@pytest.mark.asyncio
async def test_decorated_entry_holds_a_lease_for_its_estimate_and_nested_calls_admit_once():
    probe = _Probe(estimate=1 << 20)
    held = await probe.outer(512, height=2)
    assert held == 1 << 20  # the lease existed while the body ran
    assert [e for e, _ in probe.seen] == [
        "outer"
    ]  # inner ran inside the admitted request
    assert probe.seen[0][1] == {"width": 512, "height": 2}
    assert get_ledger().total("workspace") == 0 and not get_ledger().busy()
    assert not probe.has_active_requests()


@pytest.mark.asyncio
async def test_an_unestimated_entry_point_still_counts_as_busy_for_the_idle_timer():
    probe = _Probe(estimate=0)
    assert await probe.inner(1) == 0
    ledger = get_ledger()
    ran = asyncio.Event()

    @tracks_active
    async def body(self):
        assert ledger.busy()
        ran.set()

    probe_cls = type("P2", (_Probe,), {"body": body})
    await probe_cls(0).body()
    assert ran.is_set() and not ledger.busy()


@pytest.mark.asyncio
async def test_a_finished_non_llm_request_arms_the_one_idle_return_schedule(
    monkeypatch,
):
    """MS-017: an image / speech / embedding engine returns the buffer pool through the process-wide IdleMemory
    (cancelled while it runs, armed when the request ends), not through a runner."""
    events: list[str] = []
    idle = get_ledger().idle()
    monkeypatch.setattr(idle, "activity", lambda: events.append("activity"))
    monkeypatch.setattr(idle, "drained", lambda: events.append("drained"))
    await _Probe(estimate=1 << 20).inner(1)
    assert events == ["activity", "drained"]
