"""The window cells of the two DFlash batches the exit table does not reach: a restore hit that is given up, a
queued plain step that is dropped (Flash-Next only) and a lane round that fails between two rows' commits."""
# ruff: noqa: F811  (imported fixtures are used as test arguments)

from types import SimpleNamespace

import pytest

from tests.support.driver_layers import layer_for
from tests.support.round_driver_dflash_support import (  # noqa: F401
    _draft,
    _no_credit,
    restore_probe_lane_mode,
    target,
)
from tests.support.round_driver_flashnext_dflash_support import (  # noqa: F401
    dflash,
    mx,
    pin_mode,
)

pytest.importorskip("mlx_vlm.models.qwen4_exp.language")

from tests.support.round_driver_flashnext_support import (  # noqa: E402,F401
    CHUNK,
    fresh_replay_store,
    tiny,
)
from yunshu_engine import fallbacks  # noqa: E402
from yunshu_engine.arch.qwen4 import flashnext_dflash  # noqa: E402
from yunshu_engine.arch.qwen35 import dflash as qwen35_dflash  # noqa: E402
from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402

FAMILIES = ["qwen3_5", "flash_next"]
LANE = {"qwen3_5": qwen35_dflash, "flash_next": flashnext_dflash}
TOKENS = 14


@pytest.fixture
def flash_on_cpu():
    """The tiny Flash-Next runs on the CPU; the Qwen3.5 lane kernels in this module need the GPU."""
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _manager():
    from yunshu_engine.apc_manager import YunshuAPCManager

    manager = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 256},
    )
    manager._memory_headroom = lambda: 64 << 30
    return manager


@pytest.fixture(params=FAMILIES)
def family(request, monkeypatch):
    """(name, make_driver, prompt_of): the family's tiny target and drafter, and prompts of its vocabulary."""
    name = request.param
    if name == "qwen3_5":
        model = request.getfixturevalue("target")
        draft, chunk, vocab = _draft(model), 128, 500
        host = model
    else:
        request.getfixturevalue("flash_on_cpu")
        model = request.getfixturevalue("tiny")[0]
        draft, chunk, vocab = request.getfixturevalue("dflash"), CHUNK, 50
        host = SimpleNamespace(language_model=model)
        pin_mode(monkeypatch, lambda steps: False)  # lane rounds unless a test asks

    def make(apc=None):
        driver = RoundDriver(
            host,
            layer=layer_for(host),
            dflash_drafter=draft,
            stop_tokens=set(),
            chunk=chunk,
            apc=apc,
        )
        driver._credit_prefill = _no_credit
        return driver

    def prompt(n, salt=7):
        return [4 + (salt * i) % vocab for i in range(n)]

    return name, make, prompt


def _offsets(row):
    return [int(c.offset) for c in row.cache if hasattr(c, "offset")]


def _drain(driver, out):
    for _ in range(200):
        if not driver.busy():
            return out
        for event in driver.step():
            if event.token is not None:
                out.setdefault(event.handle, []).append(int(event.token))
    raise AssertionError("the driver did not finish")


def _solo(make, ids, **kw):
    driver = make(**kw)
    driver.add(Request(ids, TOKENS, handle=0))
    return _drain(driver, {})[0]


def test_a_given_up_restore_hit_prefills_cold_and_drafts(family, monkeypatch):
    _, make, prompt = family
    apc, ids = _manager(), prompt(700)
    cold = _solo(make, ids, apc=apc)
    seed = RoundDriver._seed_window
    seeded = []

    def fail_after_seeding(driver, row):
        seed(driver, row)
        if row.hit:
            seeded.append(row.hit)
            raise RuntimeError("injected: the restored hit is unusable")

    reasons = []
    record = fallbacks.record

    def noted(key, detail=None):
        reasons.append(key)
        return record(key, detail)

    monkeypatch.setattr(RoundDriver, "_seed_window", fail_after_seeding)
    monkeypatch.setattr(fallbacks, "record", noted)
    driver = make(apc=apc)
    assert driver.add(Request(ids, TOKENS, handle=0)) == 0
    row = driver.rows[0]
    assert seeded and "apc_lookup_failed" in reasons
    assert row.apc is None and not row.hit and not driver.dflash.windows
    assert id(row) not in driver.dflash.hidden  # nothing left of the dropped hit
    assert _drain(driver, {})[0] == cold
    assert driver.drafted > 0 and not driver.dflash.hidden and not driver.dflash.rings


def test_a_dropped_plain_step_rolls_the_row_back(
    flash_on_cpu, tiny, dflash, monkeypatch
):
    host = SimpleNamespace(language_model=tiny[0])
    pin_mode(monkeypatch, lambda steps: True)
    driver = RoundDriver(
        host,
        layer=layer_for(host),
        dflash_drafter=dflash,
        stop_tokens=set(),
        chunk=CHUNK,
    )
    ids = [4 + (7 * i) % 50 for i in range(40)]
    req = Request(ids, TOKENS, handle=0)
    driver.add(req)
    before = []
    forward = flashnext_dflash.FlashNextDFlash.forward

    def watched(self, lens, tokens):
        before[:] = [_offsets(r) for r in self.rows]
        return forward(self, lens, tokens)

    monkeypatch.setattr(flashnext_dflash.FlashNextDFlash, "forward", watched)
    for _ in range(100):
        driver.step()
        if driver.rows and driver.rows[0].ahead is not None:
            break
    row = driver.rows[0]
    assert row.ahead is not None and driver.dflash.windows[id(row)][1] == "plain"
    assert _offsets(row) == [n + 1 for n in before[0]]
    driver.remove(req.handle)
    assert not driver.dflash.windows
    assert _offsets(row) == before[0], "the queued step stayed in the cache"
    driver.add(Request(ids, TOKENS, handle=1))
    after = _drain(driver, {})[1]
    fresh = RoundDriver(
        host,
        layer=layer_for(host),
        dflash_drafter=dflash,
        stop_tokens=set(),
        chunk=CHUNK,
    )
    fresh.add(Request(ids, TOKENS, handle=0))
    assert after == _drain(fresh, {})[0]


def test_a_failed_lane_round_rolls_back_the_uncommitted_rows(family, monkeypatch):
    name, make, prompt = family
    driver = make()
    for handle, ids in enumerate((prompt(30), prompt(44, salt=11))):
        driver.add(Request(ids, TOKENS, handle=handle))
    module = LANE[name]
    emit = module.emit_path
    calls, failed = [], {}

    def failing(drv, row, *args, **kwargs):
        calls.append(row)
        if len(calls) == 2 and calls[0] is not row:
            failed["row"] = row
            raise RuntimeError("injected lane round failure")
        return emit(drv, row, *args, **kwargs)

    monkeypatch.setattr(module, "emit_path", failing)
    with pytest.raises(RuntimeError, match="injected lane round"):
        for _ in range(100):
            before = {id(r): _offsets(r) for r in driver.rows}
            calls.clear()
            driver.step()
    done, lost = calls[0], failed["row"]
    assert not driver.dflash.windows, "a window stayed open"
    assert _offsets(lost) == before[id(lost)], "the failed row kept its window"
    assert all(n > m for n, m in zip(_offsets(done), before[id(done)], strict=True))
