"""The guards of the reply store, each on its own (H91 N2)."""

import asyncio
from types import SimpleNamespace

from yunshu_engine import batch_runner as br
from yunshu_engine import orphan_adoption
from yunshu_engine.request_tracker import current_actor


def test_a_row_whose_window_could_not_be_undone_is_not_stored():
    from yunshu_engine.round_driver.driver import RoundDriver

    offered: list = []
    driver = object.__new__(RoundDriver)
    driver.rows, driver.batch, driver.dflash = [], None, None
    driver.layer = SimpleNamespace(
        caps=SimpleNamespace(slot_decode=False, per_token_rows=True)
    )
    driver.finish_hook = lambda row: offered.append(row.name) or True
    for name, broken in (("broken", True), ("sound", False)):
        row = SimpleNamespace(
            name=name,
            broken=broken,
            slot=None,
            cache=[object()],
            apc=None,
            context=[1, 2],
            req=SimpleNamespace(ids=[1], use_apc=True, cache_store=True),
        )
        driver._store_reply(row, True)
    assert offered == ["sound"]


def test_an_early_store_leaves_no_standing_copy(monkeypatch):
    staged: list = []
    monkeypatch.setattr(br, "_standing_plan", lambda caches: "copy")
    monkeypatch.setattr(
        br, "_stage_standing", lambda *a, **kw: staged.append(a) or True
    )
    runner = object.__new__(br.BatchRunner)
    runner._store_decode_cache = lambda *a, **kw: True
    group = SimpleNamespace(gen=SimpleNamespace(apc=None), driver_salt=0)
    job = SimpleNamespace(priority=0)
    runner._defer_decode_cache(group, job, caches=[])
    runner._defer_decode_cache(
        group, job, caches=[]
    )  # the newer reply: the older is stored early
    assert not staged
    runner._flush_decode_cache()  # the idle store does leave it standing
    assert len(staged) == 1


def test_the_engine_tells_the_orphan_rule_whose_request_it_is(monkeypatch):
    from yunshu_engine.engine_generate import GenerateMixin

    seen: dict = {}

    async def run(key, start, caller_cancel, grace, limit, **kw):
        seen.update(kw)
        return
        yield

    monkeypatch.setattr(orphan_adoption, "run", run)
    engine = object.__new__(GenerateMixin)
    engine.model_name = "m"
    engine._num_requests_processed = engine._total_reasoning_tokens = 0
    messages = [{"role": "user", "content": "one"}]

    async def go():
        current_actor.set("key:7")
        stream = engine._adoptable_stream(
            messages,
            None,
            "key",
            {"lora_adapter": "adapter", "cache_salt": "salt"},
        )
        async for _ in stream:
            pass

    asyncio.run(go())
    assert seen["history"]() == orphan_adoption.history_of(
        "m", messages, "key:7", "adapter", "salt"
    )
