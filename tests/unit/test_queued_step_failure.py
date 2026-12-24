"""B-533: a pipelined step draws its token, then queues the next one; a failure there takes nothing already drawn."""
# ruff: noqa: F811  (imported fixtures are used as test arguments)

from types import SimpleNamespace

import pytest

from tests.support.driver_layers import layer_for

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm.models.qwen4_exp.language")

from tests.support.round_driver_flashnext_support import (  # noqa: E402,F401
    CHUNK,
    PROMPTS,
    cpu,
    fresh_replay_store,
    tiny,
)
from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402

AT = 4


def _driver(lm):
    host = SimpleNamespace(language_model=lm)
    return RoundDriver(host, layer=layer_for(host), stop_tokens=set(), chunk=CHUNK)


def _run(driver, out):
    for _ in range(100):
        if not driver.busy():
            return out
        out += [int(e.token) for e in driver.step() if e.token is not None]
    raise AssertionError("the driver did not finish")


def _fail_when_queuing(monkeypatch, fired):
    queue = RoundDriver._queue_ahead

    def failing(driver, rows, draws):
        if rows[0].generated < AT - 1 or fired:
            return queue(driver, rows, draws)

        def broken(*args):
            fired.append(rows[0].generated)
            raise RuntimeError("injected: the next step cannot run")

        with monkeypatch.context() as m:
            m.setattr(driver, "_forward", broken)
            return queue(driver, rows, draws)

    monkeypatch.setattr(RoundDriver, "_queue_ahead", failing)


def test_the_drawn_token_goes_out_before_the_failure(tiny, monkeypatch):
    lm, _ = tiny
    whole = _driver(lm)
    whole.add(Request(PROMPTS[0], 12, handle=0))
    reference = _run(whole, [])
    fired: list = []
    _fail_when_queuing(monkeypatch, fired)
    driver = _driver(lm)
    driver.add(Request(PROMPTS[0], 12, handle=0))
    out: list = []
    with pytest.raises(RuntimeError, match="injected"):
        _run(driver, out)
    assert fired and out == reference[: fired[0] + 1]


def test_a_reply_that_stops_on_that_token_is_complete(tiny, monkeypatch):
    lm, _ = tiny
    whole = _driver(lm)
    whole.add(Request(PROMPTS[0], 12, handle=0))
    reference = _run(whole, [])
    assert reference[AT - 1] not in reference[: AT - 1]
    fired: list = []
    _fail_when_queuing(monkeypatch, fired)
    driver = _driver(lm)
    driver.stop_tokens = {reference[AT - 1]}
    stored: list = []
    driver.finish_hook = lambda row: stored.append(row.req.handle)
    driver.add(Request(PROMPTS[0], 12, handle=0))
    out = _run(driver, [])
    assert fired and out == reference[:AT]
    # its recurrent state cannot be vouched for: the reply is complete, its cache is not stored
    assert not stored
    control = _driver(lm)
    control.stop_tokens = {reference[AT - 1]}
    control.finish_hook = lambda row: stored.append(row.req.handle)
    control.add(Request(PROMPTS[0], 12, handle=1))
    monkeypatch.undo()
    assert _run(control, []) == reference[:AT] and stored == [1]
