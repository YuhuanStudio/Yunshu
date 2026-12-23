"""``pooling_type`` requests run as several engine tasks, as embed() does (H47 F2)."""

from __future__ import annotations

import asyncio

import pytest

from yunshu_gateway.routers.embeddings import _generate_embeddings


@pytest.mark.usefixtures("without_memory_admission")
def test_a_pooled_batch_is_not_one_engine_task(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUX_SLICE_MS", "1")
    parts: list[int] = []

    class _Engine:
        def pool(self, texts, pooling_type):
            import time

            parts.append(len(texts))
            time.sleep(0.002 * len(texts))
            return [[3.0, 4.0] for _ in texts]

    out = asyncio.run(_generate_embeddings(_Engine(), ["x"] * 6, pooling_type="CLS"))
    assert out == [[0.6, 0.8]] * 6 and sum(parts) == 6 and len(parts) > 1


@pytest.mark.usefixtures("without_memory_admission")
def test_the_buffers_are_given_back_once_per_request(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUX_SLICE_MS", "1")
    calls: list[str] = []

    class _Engine:
        def embed(self, texts):
            import time

            calls.append("slice")
            time.sleep(0.002 * len(texts))
            return [[1.0] for _ in texts]

        def release_batch(self):
            calls.append("release")

    asyncio.run(_generate_embeddings(_Engine(), ["x"] * 6))
    assert calls.count("release") == 1 and calls[-1] == "release" and len(calls) > 2
