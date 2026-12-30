"""The load trace measures continuing delivery, including hidden control tokens."""

import asyncio
import importlib.util
import json
from types import SimpleNamespace

import pytest

from tests.support.harness_path import harness_path

spec = importlib.util.spec_from_file_location(
    "load_beside_stages", harness_path("load_beside_stages.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


@pytest.mark.parametrize("delivered,complete", [(60, True), (12, False)])
def test_load_trace_counts_delivered_ids_separately_from_the_generation_budget(
    tmp_path, monkeypatch, delivered, complete
):
    import mlx.core as mx

    from yunshu_engine import engine

    class FakeEngine:
        def __init__(self, path):
            self.path = path

        def load(self):
            pass

        prefetch_weights = _load_vision_model = _finish_engine_load = (
            _build_memory_gate
        ) = load

        async def _load_probe(self):
            pass

        _warm_prompt_prefill = _load_probe

        async def start(self):
            self.load()
            await asyncio.sleep(0)

        async def stop(self):
            pass

        async def generate_stream(self, **kwargs):
            # Four generated control IDs do not reach new_token_ids. The
            # measured chat still finishes normally and survives the load.
            for index in range(kwargs["max_tokens"]):
                await asyncio.sleep(0)
                yield SimpleNamespace(
                    error=None, new_token_ids=[index] if index < delivered else []
                )

    monkeypatch.setattr(engine, "Engine", FakeEngine)
    monkeypatch.setattr(mx, "get_peak_memory", lambda: 0)
    args = SimpleNamespace(
        active="active",
        loading="loading",
        tokens=64,
        fire_after=2,
        cache_state="uncontrolled",
        out=str(tmp_path / "trace.json"),
    )
    result = asyncio.run(mod.run(args))
    report = json.loads((tmp_path / "trace.json").read_text())
    assert report["token_count"] == delivered
    assert report["requested_max_tokens"] == 64
    assert report["stream_finished_normally"] is True
    assert (report["chunks_after_load"] >= 20) is complete
    assert report["complete"] is complete
    assert result == (0 if complete else 1)
