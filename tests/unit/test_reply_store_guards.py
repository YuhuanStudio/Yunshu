"""The guards of the reply store, each on its own (H91 N2)."""

import asyncio
from types import SimpleNamespace

import pytest

from yunshu_engine import batch_runner as br
from yunshu_engine import orphan_adoption
from yunshu_engine.request_tracker import current_actor
from yunshu_engine.round_driver.recovery import Recovery


def test_a_row_whose_window_could_not_be_undone_is_not_stored():
    from yunshu_engine.round_driver.driver import RoundDriver

    offered: list = []
    driver = object.__new__(RoundDriver)
    driver.recovery = Recovery(driver)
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


def _copying_driver(rows, **over):
    from yunshu_engine.round_driver.driver import RoundDriver

    driver = object.__new__(RoundDriver)
    driver.rows, driver.dflash = rows, None
    driver.layer = SimpleNamespace(
        caps=SimpleNamespace(slot_decode=True, per_token_rows=False)
    )
    driver.batch = SimpleNamespace(packed_slot_rows=True, slots=None)
    driver.head, driver.reply_room = None, None
    driver.recovery, driver.others = Recovery(driver), None
    for name, value in over.items():
        setattr(driver, name, value)
    return driver


def _finished(**over):
    row = SimpleNamespace(
        broken=False,
        slot=0,
        cache=None,
        apc=object(),
        context=[1, 2],
        drafting=False,
        req=SimpleNamespace(ids=[1], use_apc=True, cache_store=True),
    )
    row.__dict__.update(over)
    return row


@pytest.mark.parametrize("place", ["cut_out", "store"])
@pytest.mark.parametrize(
    "error", [RuntimeError("[METAL] Command buffer execution failed"), ValueError("x")]
)
def test_a_device_failure_while_a_reply_is_copied_reaches_the_other_rows(place, error):
    """Their next step is queued: without this it would hand out tokens of work that never ran."""
    other = object()

    def fail(*a):
        raise error

    if place == "cut_out":
        driver = _copying_driver([other], finish_hook=lambda row: True)
        driver.batch.cut_out = fail
        row = _finished()
    else:
        driver = _copying_driver([other], finish_hook=fail)
        driver.batch.cut_out = lambda row: setattr(row, "cache", [object()])
        row = _finished()
    stop = driver._store_reply(row, False)
    device = str(error).startswith("[METAL]")
    assert stop is device
    assert driver.recovery.late is (error if device else None)
    if device:  # inside a step it has failed at once
        driver.recovery.inside, row.cache = True, None
        driver.recovery.late = None
        with pytest.raises(RuntimeError, match="METAL"):
            driver._store_reply(row, False)


def test_an_early_store_raises_a_device_failure_and_an_idle_one_logs_it():
    error = RuntimeError("[METAL] Command buffer execution failed")

    def fail(*a, **kw):
        raise error

    runner = object.__new__(br.BatchRunner)
    runner._store_decode_cache = fail
    pending = (
        SimpleNamespace(gen=SimpleNamespace(apc=None), driver_salt=0),
        SimpleNamespace(priority=0),
        [],
        None,
    )
    told: list = []
    runner.driver = SimpleNamespace(
        recovery=SimpleNamespace(inside=False, saw=told.append), rows=[]
    )
    runner._background_driver = None
    runner._decode_pending = pending
    runner._flush_decode_cache()  # by itself: no error, but rows with queued work hear of it
    assert told == [error]
    runner._decode_pending = pending
    with pytest.raises(RuntimeError, match="METAL"):
        runner._flush_decode_cache(stand=False)


def test_a_failed_step_drops_the_reply_kept_for_later():
    """Its arrays may be ones the failed step was still writing: after a timeout too, when no memory is short."""
    runner = object.__new__(br.BatchRunner)
    runner._decode_pending = ("group", "job", [], None)
    assert runner._relieve(None, False, False) is False
    assert "_decode_pending" not in runner.__dict__
