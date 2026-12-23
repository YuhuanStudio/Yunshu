"""A sentence encoder's request reserves the measured working set, and the route hands it to the ledger (B-503)."""

from __future__ import annotations

import asyncio
import json

from yunshu_engine.encoder_embedding_engine import EncoderEmbeddingEngine
from yunshu_engine.workspace_estimates import GIB
from yunshu_gateway.routers.embeddings import _generate_embeddings


def _engine(tmp_path, hidden):
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": hidden}))
    return EncoderEmbeddingEngine(str(tmp_path))


def test_the_estimate_follows_the_longest_text_and_the_width(tmp_path):
    small = _engine(tmp_path, 384)
    ask = small.workspace_bytes
    assert ask("embed", {"texts": []}) == 0
    assert ask("embed", {"texts": ["a" * 20, "b"]}) == int(0.013 * GIB)
    assert ask("embed", {"texts": ["a" * 100]}) == int(0.054 * GIB)
    assert ask("embed", {"texts": ["a" * 100_000]}) == int(0.218 * GIB)
    large = _engine(tmp_path, 1024)
    assert large.workspace_bytes("embed", {"texts": ["a" * 600]}) == int(0.541 * GIB)


def test_the_route_reserves_it(monkeypatch):
    seen: list[int] = []

    class _Engine:
        def workspace_bytes(self, entry, params):
            return 1000 * len(max(params["texts"], key=len))

        def embed(self, texts):
            return [[1.0] for _ in texts]

        async def run_on_mlx(self, fn, *args, workspace=0):
            seen.append(workspace)
            return fn(*args)

    monkeypatch.setenv("YUNSHU_AUX_SLICE_MS", "0")
    asyncio.run(_generate_embeddings(_Engine(), ["ab", "abcd"]))
    assert seen and seen[0] == 4000
