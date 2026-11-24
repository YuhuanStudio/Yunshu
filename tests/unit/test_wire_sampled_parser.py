"""MCP generate builds its engine kwargs through the shared CanonicalRequest."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from tests.support.gateway_registry import registry
from yunshu_gateway.routers.mcp import _tool_generate
from yunshu_gateway.wire.parsers import sampled
from yunshu_gateway.wire.request import to_engine_kwargs


def test_parse_keeps_sampling_and_defaults_priority():
    smp = dict.fromkeys(sampled.SAMPLING_KEYS, None) | {"temperature": 0.3, "top_k": 7}
    creq = sampled.parse(smp, max_tokens=9, seed=5, stop=["x"])
    kw = to_engine_kwargs(creq, cancel_event=None)
    assert (kw["temperature"], kw["top_k"], kw["max_tokens"]) == (0.3, 7, 9)
    assert (kw["seed"], kw["stop"], kw["priority"]) == (5, ["x"], 0)


@pytest.mark.asyncio
async def test_mcp_generate_passes_the_canonical_kwargs():
    seen = {}

    class _Engine:
        async def generate(self, prompt=None, **kw):
            seen.update(kw)
            return {"text": "ok"}

    async def _for_model(model):
        return _Engine()

    with patch.object(registry(), "get_engine_for_model", _for_model):
        res = await _tool_generate(
            registry(),
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 5,
                "temperature": 0.2,
                "seed": 3,
                "stop": ["z"],
            },
            1,
        )
    assert res["result"]["content"][0]["text"] == "ok", res
    assert (seen["max_tokens"], seen["temperature"], seen["seed"], seen["stop"]) == (
        5,
        0.2,
        3,
        ["z"],
    )
    assert seen["priority"] == 0
