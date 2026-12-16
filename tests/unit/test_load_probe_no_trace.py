"""The load probe (one real generation step at load) leaves no trace: no prefix-cache entry or lookup, no inter-token sample, the
block-use counters as they were, no served-request count; and it refuses a model whose step fails with the step's own error."""

from __future__ import annotations

import asyncio
import json

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from tests.support.cpu_models import build_qwen3_dir, qwen_vocab_gguf, session_dir  # noqa: E402
from tests.support.cpu_serve import serve  # noqa: E402

pytestmark = [
    pytest.mark.slow,
    # one worker runs every model-loading test (xdist_group): eight workers on the 36 GB M3
    # helper exhaust the Metal working set when these pile up (zeroadapt suite failures
    # 12-13/12-14); needs --dist loadgroup (in addopts)
    pytest.mark.xdist_group("metal-serve"),
    pytest.mark.skipif(
        qwen_vocab_gguf() is None,
        reason="Qwen vocab GGUF absent: run `python -m tests.support.cpu_models`",
    ),
]


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


@pytest.fixture(scope="module")
def model_dir():
    return build_qwen3_dir(session_dir("probe-qwen3"))


def _trace(engine):
    from yunshu_engine import engagement
    from yunshu_engine.server_metrics import get_server_metrics

    apc = engine.get_stats().get("apc") or {}
    return {
        "engagement": engagement.snapshot(),
        "itl": len(get_server_metrics()._itl_samples),
        "requests": engine._num_requests_processed,
        "apc": json.dumps(
            {
                k: v
                for k, v in apc.items()
                if k
                in ("entries", "exact_entries", "hits", "misses", "stores", "lookups")
            },
            sort_keys=True,
        ),
    }


def test_the_probe_leaves_no_trace(model_dir):
    with serve(model_dir, YUNSHU_APC_DISK=0) as (_client, engine):
        before = _trace(engine)
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(engine._load_probe())
        finally:
            loop.close()
        assert _trace(engine) == before


def test_a_failing_step_refuses_the_load_with_its_own_error(model_dir, monkeypatch):
    from yunshu_engine.engine import Engine

    async def boom(self, *a, **k):
        raise ValueError("block X cannot read this layer")

    with serve(model_dir, YUNSHU_APC_DISK=0) as (_client, engine):
        monkeypatch.setattr(Engine, "_generate_vlm_runner_text", boom)
        loop = asyncio.new_event_loop()
        try:
            with pytest.raises(
                RuntimeError,
                match="load probe: ValueError: block X cannot read this layer",
            ):
                loop.run_until_complete(engine._load_probe())
        finally:
            loop.close()
