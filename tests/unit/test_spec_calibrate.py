import asyncio
import contextlib
import json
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


class _Driver:
    def __init__(self):
        self.head = object()
        self.dropped = False

    @contextlib.contextmanager
    def head_suspended(self):
        saved, self.head = self.head, None
        try:
            yield
        finally:
            self.head = saved

    def drop_head(self):
        self.head, self.dropped = None, True


def _engine(rates, monkeypatch, cfg=UNLISTED):
    """An Engine stand-in with the real calibration methods; ``rates`` are the four stream_rate results in order
    (warm-up, head, warm-up, plain)."""
    queue = list(rates)
    seen_heads = []

    async def stream_rate(tokens, **_kw):
        async for _ in tokens:
            pass
        seen_heads.append(driver.head is not None)
        return queue.pop(0)

    monkeypatch.setattr(spec_calibrate, "stream_rate", stream_rate)
    driver = _Driver()

    async def aiter_tokens(ids, **kw):
        yield 1

    runner = types.SimpleNamespace(
        driver=driver, drafter=object(), aiter_tokens=aiter_tokens
    )
    tok = types.SimpleNamespace(encode=lambda text, add_special_tokens=False: [1, 2, 3])
    eng = types.SimpleNamespace(
        _spec_choice=spec_select.SpecChoice("mtp", None, "x", True),
        _batch_runner=runner,
        _model_path="m",
        _tokenizer=tok,
        _get_eos_ids=lambda: [2],
        _config=cfg,
    )
    eng._measure_spec = lambda r, sc: Engine._measure_spec(eng, r, sc)
    return eng, driver, runner, seen_heads


def test_a_slower_head_is_dropped_and_remembered(cache, monkeypatch, caplog):
    eng, driver, runner, seen = _engine([10, 60.0, 10, 80.0], monkeypatch)
    with caplog.at_level("INFO", logger="yunshu_engine.engine"):
        asyncio.run(Engine._calibrate_spec(eng))
    from yunshu_verify import ab

    # the verify tool's engaged mode is the last "Batch runner" line: the dropped head must show as off
    assert (
        ab.engaged_spec_mode("Batch runner: apc=1 draft=mtp block=6\n" + caplog.text)
        == "off"
    )
    assert seen == [True, True, False, False]  # the plain passes ran without the head
    assert driver.dropped and driver.head is None and runner.drafter is None
    assert spec_calibrate.cached_choice("m") == "none"


def test_a_faster_head_stays(cache, monkeypatch):
    eng, driver, runner, _ = _engine([10, 150.0, 10, 80.0], monkeypatch)
    asyncio.run(Engine._calibrate_spec(eng))
    assert not driver.dropped and driver.head is not None and runner.drafter is not None
    assert spec_calibrate.cached_choice("m") == "mtp"


def test_a_failed_measurement_stores_nothing_and_the_table_decides(cache, monkeypatch):
    eng, driver, runner, _ = _engine([None, None, None, None], monkeypatch, cfg=NINE)
    asyncio.run(Engine._calibrate_spec(eng))
    assert spec_calibrate.cached_choice("m") is None
    assert driver.dropped  # NINE is a measured-loss shape
    eng2, driver2, _r, _s = _engine([None] * 4, monkeypatch, cfg=UNLISTED)
    asyncio.run(Engine._calibrate_spec(eng2))
    assert not driver2.dropped  # an unlisted shape keeps its head


def test_nothing_runs_when_a_verdict_exists_or_calibration_is_off(cache, monkeypatch):
    spec_calibrate.store_choice("m", 150.0, 80.0)
    eng, driver, _r, seen = _engine([], monkeypatch)
    asyncio.run(Engine._calibrate_spec(eng))
    assert seen == []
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
    # the engine's warm-up calibration only runs for the automatic choice
    eng, driver, runner, seen = _engine([10, 60.0, 10, 80.0], monkeypatch)
    eng._spec_choice = got
    asyncio.run(Engine._calibrate_spec(eng))
    assert seen == [] and not driver.dropped and runner.drafter is not None
