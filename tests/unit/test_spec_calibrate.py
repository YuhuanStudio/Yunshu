import asyncio
import json
import threading
import types

import pytest

from yunshu_engine import settings, spec_calibrate, spec_select
from yunshu_engine.engine import Engine
from yunshu_engine.kernels import gpu_probe

NINE = {
    "model_type": "qwen3_5",
    "text_config": {"num_hidden_layers": 32, "hidden_size": 4096},
}
UNLISTED = {
    "model_type": "qwen3_5",
    "text_config": {"num_hidden_layers": 40, "hidden_size": 4096},
}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_probe, "_cert_file", lambda: tmp_path / "certs.json")
    monkeypatch.setattr(
        gpu_probe,
        "caps",
        lambda: type("C", (), {"fingerprint": lambda self: "dev"})(),
    )
    monkeypatch.setattr(spec_calibrate, "cache_name", lambda p: "spec_choice|ckpt|1")
    monkeypatch.setattr("yunshu_engine.model_discovery.hf_cache_snapshots", lambda: [])
    return tmp_path / "certs.json"


def _choose(cfg, tmp_path):
    return spec_select.choose(
        cfg, spec_family=True, mtp_capable=True, models_dir=tmp_path, measure_path="m"
    )


def test_decide_needs_a_margin():
    assert spec_calibrate.decide(81.0, 80.0) == "none"
    assert spec_calibrate.decide(90.0, 80.0) == "mtp"


def test_verdict_is_remembered_per_device_and_checkpoint(cache):
    assert spec_calibrate.cached_choice("m") is None
    assert spec_calibrate.store_choice("m", 60.0, 80.0) == "none"
    assert spec_calibrate.cached_choice("m") == "none"
    assert list(json.loads(cache.read_text()).values())[0]["plain_tps"] == 80.0


def test_stream_rate_excludes_the_first_token_and_rejects_short_streams():
    clock = iter(range(1000))

    async def tokens(n):
        for _ in range(n):
            yield 1

    rate = asyncio.run(
        spec_calibrate.stream_rate(tokens(101), clock=lambda: next(clock) * 0.01)
    )
    assert rate == pytest.approx(100.0)
    assert asyncio.run(spec_calibrate.stream_rate(tokens(10))) is None


def test_select_reads_the_remembered_verdict_and_never_loads_a_slower_head(
    cache, tmp_path
):
    got = _choose(NINE, tmp_path)
    assert (
        got.kind == "mtp" and "to be measured" in got.reason
    )  # table ignored: measure
    spec_calibrate.store_choice("m", 60.0, 80.0)
    got = _choose(NINE, tmp_path)
    assert got.kind == "none" and "measured earlier" in got.reason
    spec_calibrate.store_choice("m", 150.0, 80.0)
    assert _choose(NINE, tmp_path).kind == "mtp"


def test_force_and_the_off_switch(cache, tmp_path, monkeypatch):
    spec_calibrate.store_choice("m", 60.0, 80.0)
    monkeypatch.setenv("YUNSHU_DRAFT", "mtp")
    assert _choose(NINE, tmp_path).kind == "mtp"
    monkeypatch.delenv("YUNSHU_DRAFT")
    monkeypatch.setenv("YUNSHU_SPEC_CALIBRATE", "0")
    assert _choose(NINE, tmp_path).kind == "none"  # the per-shape table is the fallback
    assert _choose(UNLISTED, tmp_path).kind == "mtp"


def test_a_verdict_of_an_earlier_version_serves_until_this_one_measures(
    cache, tmp_path, monkeypatch
):
    version = {"now": "1"}
    monkeypatch.setattr(
        spec_calibrate, "cache_name", lambda p: f"spec_choice|ckpt|{version['now']}"
    )
    assert spec_calibrate.remembered("m") == (None, False)
    got = _choose(UNLISTED, tmp_path)
    assert got.kind == "mtp" and not got.plain and not got.measured
    # a shape in the table of slower heads is served plain, with its head loaded for the measurement
    got = _choose(NINE, tmp_path)
    assert got.kind == "mtp" and got.plain and not got.measured
    spec_calibrate.store_choice("m", 60.0, 80.0)
    version["now"] = "2"
    assert spec_calibrate.remembered("m") == ("none", False)
    got = _choose(NINE, tmp_path)
    # the head is loaded (it can be measured again) but requests do not draft
    assert got.kind == "mtp" and got.plain and not got.measured
    spec_calibrate.store_choice("m", 150.0, 80.0)
    version["now"] = "3"
    got = _choose(NINE, tmp_path)
    assert got.kind == "mtp" and not got.plain and not got.measured
    version["now"] = "2"
    got = _choose(NINE, tmp_path)
    assert got.measured and not got.plain


def _calibration(rates, busy=lambda: False, during=None, idle_s=0.02):
    """``IdleCalibration`` over fake passes: ``during(n)`` runs inside pass ``n``."""
    queue, ran = list(rates), []

    async def run_pass(draft, cancel):
        ran.append(draft)
        if during is not None:
            during(len(ran))
        await asyncio.sleep(0.03)
        return queue.pop(0)

    return (
        spec_calibrate.IdleCalibration(run_pass, busy, idle_s=idle_s, tick_s=0.005),
        ran,
    )


def test_four_passes_run_when_nothing_else_does():
    passes, ran = _calibration([1.0, 60.0, 1.0, 80.0])
    assert asyncio.run(passes.rates()) == (60.0, 80.0)
    assert ran == [True, True, False, False] and passes.given_way == 0


def test_a_pass_something_ran_beside_is_stopped_and_taken_again():
    work = {"on": False}
    seen: list = []

    def during(n):
        if n == 2:  # a request arrives inside the timed pass with drafts
            work["on"] = True
            asyncio.get_running_loop().call_later(0.015, lambda: work.update(on=False))

    passes, ran = _calibration(
        [1.0, 999.0, 60.0, 1.0, 80.0], lambda: work["on"], during
    )
    inner = passes.run_pass

    async def watched(draft, cancel):
        got = await inner(draft, cancel)
        seen.append(cancel.is_set())
        return got

    passes.run_pass = watched
    # the rate measured beside the request (999) is not the verdict's; the compile pass is not repeated
    assert asyncio.run(passes.rates()) == (60.0, 80.0)
    assert ran == [True, True, True, False, False]
    assert seen == [False, True, False, False, False] and passes.given_way == 1


def test_no_pass_starts_while_work_runs():
    passes, ran = _calibration([1.0] * 4, lambda: True)

    async def go():
        task = asyncio.ensure_future(passes.rates())
        await asyncio.sleep(0.1)
        task.cancel()

    asyncio.run(go())
    assert ran == []


class _Runner:
    drafting_off = False
    calibration_cancel = None

    def __init__(self):
        self.drafter = object()
        self.ledger = types.SimpleNamespace(working=lambda exclude=None: False)
        self.drafted: list = []

    async def aiter_tokens(self, ids, **kw):
        self.drafted.append(kw["allow_draft"])
        assert self.calibration_cancel is kw["cancel_event"]
        yield 1


def _engine(rates, monkeypatch, cfg=UNLISTED, choice=None):
    """An Engine stand-in with the real calibration methods; ``rates`` are the four stream_rate results in order."""
    queue = list(rates)

    async def stream_rate(tokens, **_kw):
        async for _ in tokens:
            pass
        return queue.pop(0)

    monkeypatch.setattr(spec_calibrate, "stream_rate", stream_rate)
    runner = _Runner()
    tok = types.SimpleNamespace(encode=lambda text, add_special_tokens=False: [1, 2, 3])
    eng = Engine.__new__(Engine)
    eng._spec_choice = choice or spec_select.SpecChoice("mtp", None, "x", True)
    eng._batch_runner = runner
    eng._model_path = "m"
    eng._tokenizer = tok
    eng._get_eos_ids = lambda: [2]
    eng._config = cfg
    eng._active_count = 0
    eng._calibration_idle_s = 0.01
    return eng, runner


def _run(eng):
    async def go():
        eng._schedule_calibration()
        if eng._calibration is not None:
            await eng._calibration

    asyncio.run(go())


def test_the_load_schedules_and_does_not_wait(cache, monkeypatch):
    eng, runner = _engine([10, 60.0, 10, 80.0], monkeypatch)

    async def go():
        eng._schedule_calibration()
        assert eng._calibration is not None and runner.drafted == []
        assert eng.spec_state() == {"mode": "mtp", "measured": False}
        await eng._calibration

    asyncio.run(go())
    assert runner.drafted == [True, True, False, False]


def test_a_slower_head_stops_drafting_and_is_remembered(cache, monkeypatch, caplog):
    eng, runner = _engine([10, 60.0, 10, 80.0], monkeypatch)
    with caplog.at_level("INFO", logger="yunshu_engine.engine"):
        _run(eng)
    from yunshu_verify import ab

    # the verify tool's engaged mode is the last "Batch runner" line
    assert (
        ab.engaged_spec_mode("Batch runner: apc=1 draft=mtp block=6\n" + caplog.text)
        == "off"
    )
    assert runner.drafting_off and spec_calibrate.cached_choice("m") == "none"
    assert eng.spec_state() == {"mode": "off", "measured": True}


def test_a_faster_head_stays(cache, monkeypatch):
    eng, runner = _engine([10, 150.0, 10, 80.0], monkeypatch)
    _run(eng)
    assert not runner.drafting_off and spec_calibrate.cached_choice("m") == "mtp"
    assert eng.spec_state() == {"mode": "mtp", "measured": True}


def test_a_failed_measurement_stores_nothing_and_the_table_decides(cache, monkeypatch):
    eng, runner = _engine([None] * 4, monkeypatch, cfg=NINE)
    _run(eng)
    assert spec_calibrate.cached_choice("m") is None
    assert runner.drafting_off  # NINE is a measured-loss shape
    assert eng.spec_state() == {"mode": "off", "measured": False}
    eng2, runner2 = _engine([None] * 4, monkeypatch, cfg=UNLISTED)
    _run(eng2)
    assert not runner2.drafting_off


def test_an_earlier_plain_verdict_serves_plain_and_is_measured_with_drafts(
    cache, monkeypatch
):
    choice = spec_select.SpecChoice("mtp", None, "earlier", True, plain=True)
    eng, runner = _engine([10, 150.0, 10, 80.0], monkeypatch, choice=choice)

    async def go():
        eng._schedule_calibration()
        assert runner.drafting_off
        await eng._calibration

    asyncio.run(go())
    assert runner.drafted == [True, True, False, False] and not runner.drafting_off


def test_nothing_is_scheduled_for_a_measured_or_forced_choice(cache, monkeypatch):
    for choice in (
        spec_select.SpecChoice("mtp", None, "x", True, measured=True),
        spec_select.SpecChoice("mtp", None, "forced", False),
    ):
        eng, _runner = _engine([], monkeypatch, choice=choice)
        _run(eng)
        assert eng._calibration is None
    monkeypatch.setenv("YUNSHU_SPEC_CALIBRATE", "0")
    eng, _runner = _engine([], monkeypatch)
    _run(eng)
    assert eng._calibration is None
    monkeypatch.delenv("YUNSHU_SPEC_CALIBRATE")
    assert settings.get_bool("YUNSHU_SPEC_CALIBRATE")


def test_an_explicit_mtp_setting_keeps_the_head_even_when_calibration_would_drop_it(
    cache, tmp_path, monkeypatch
):
    spec_calibrate.store_choice(
        "m", 60.0, 80.0
    )  # a remembered verdict: plain is faster
    assert _choose(NINE, tmp_path).kind == "none"
    monkeypatch.setenv("YUNSHU_MTP", "1")
    got = _choose(NINE, tmp_path)
    assert got.kind == "mtp" and not got.automatic and "forced" in got.reason
    assert not got.plain


def test_a_new_job_stops_the_pass_and_does_not_draft_when_drafting_is_off():
    from yunshu_engine.batch_runner import BatchRunner

    runner = BatchRunner.__new__(BatchRunner)
    runner.drafter = object()
    runner.drafting_off = True
    runner.calibration_cancel = mine = threading.Event()
    assert runner._drafting(True, mine) and not mine.is_set()  # the pass itself
    assert not runner._drafting(True, threading.Event()) and mine.is_set()
    runner.drafting_off, runner.calibration_cancel = False, None
    assert runner._drafting(True, None) and not runner._drafting(False, None)


def test_a_verdict_of_an_earlier_draft_path_is_measured_again(cache, monkeypatch):
    """The heads with fp32 norms were measured while every readout copied the vocabulary head."""
    from yunshu_engine.apc import fingerprint

    monkeypatch.undo()
    monkeypatch.setattr(fingerprint, "checkpoint_fingerprint", lambda p, **k: "ckpt")
    now = spec_calibrate.cache_name("m")
    monkeypatch.setattr(spec_calibrate, "DRAFT_PATH_REVISION", 1)
    before = spec_calibrate.cache_name("m")
    assert now != before
    # ``remembered`` finds the older one by everything before the last bar
    assert now.rsplit("|", 1)[0] == before.rsplit("|", 1)[0]
