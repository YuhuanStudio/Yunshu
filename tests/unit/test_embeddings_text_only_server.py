"""A server with only a model that cannot embed answers a clear 400, not a 500 (B-489)."""

from __future__ import annotations

import pytest

from .faults.conftest import make_app  # noqa: F401
from .faults.harness import FakeEngine, asgi_call, running_app


@pytest.mark.parametrize("model", ["anything", "fault-model"])
async def test_a_server_that_cannot_embed_says_so(make_app, model):  # noqa: F811
    eng = FakeEngine()
    eng._tokenizer = None
    app = make_app(eng)
    async with running_app(app):
        r = await asgi_call(
            app, "POST", "/v1/embeddings", {"model": model, "input": "x"}
        )
    assert r.status == 400 and "cannot produce embeddings" in r.text, r.text
