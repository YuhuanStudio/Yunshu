"""An omni reply that stopped at its token limit says so, to the client too."""

from __future__ import annotations

import pytest

from yunshu_engine import omni_engine


@pytest.mark.parametrize(
    "generated,cut", [([5, 6, 7], True), ([5, 6, 2], False), ([5], False)]
)
def test_cut_is_a_limit_reached_without_a_stop(generated, cut):
    assert omni_engine.cut_at_limit(generated, 3, {2}) is cut


@pytest.mark.asyncio
@pytest.mark.parametrize("cut", [True, False])
async def test_the_done_chunk_names_the_stop_reason(monkeypatch, cut):
    engine = omni_engine.OmniEngine.__new__(omni_engine.OmniEngine)
    engine.speaker, engine._valid_speakers = "Ethan", None
    engine.thinker_max, engine.sample_rate = 8, 24000

    async def loaded():
        return None

    async def materialized(*a):
        yield ("text", "hello")
        if cut:
            yield ("cut", None)

    monkeypatch.setattr(engine, "aload", loaded, raising=False)
    monkeypatch.setattr(engine, "_neutralized", lambda c: c, raising=False)
    monkeypatch.setattr(engine, "_iter_materialized", materialized, raising=False)
    monkeypatch.setattr(omni_engine, "_resolve_speaker", lambda *a: "Ethan")
    chunks = [c async for c in engine.stream("hi")]
    assert [c.kind for c in chunks] == ["text", "done"]
    assert chunks[-1].data["finish_reason"] == ("length" if cut else "stop")
