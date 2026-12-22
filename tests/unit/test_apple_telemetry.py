"""CPU-only fakes: energy units, phase coverage, native ownership and failures."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from yunshu_engine.telemetry import apple, sampler


def reading(seconds=1.0):
    return apple.EnergyReading(
        seconds,
        {"GPU Energy": 10.0, "CPU Energy": 5.0, "ANE": 1.0, "DRAM": 2.0},
        [("OFF", 25), ("P1", 25), ("P2", 50)],
    )


def test_power_frequency_and_snapshot_copy():
    host = sampler.HostSampler()
    host.publish(reading(), 10, {"die_max_c": 70.0}, [300, 600])
    snap = host.snapshot()
    assert snap["watts"]["reported_domains_sum"] == 18
    assert snap["gpu"]["frequency_mhz"] == 500
    assert snap["gpu"]["active_residency_ratio"] == 0.75
    snap["watts"]["gpu"] = 100
    assert host.snapshot()["watts"]["gpu"] == 10
    assert sampler.frequency(reading().gpu_states, [300])[0] is None


def test_energy_windows_clipping_tail_and_receipt():
    host = sampler.HostSampler()
    host.publish(reading(), 10, {}, [300, 600])
    host.publish(reading(), 11, {}, [300, 600])
    stats = SimpleNamespace(
        t_admit=9.5,
        t_prefill_end=10,
        t_first=10.1,
        t_last=11.5,
        prompt_tokens=20,
        cached_tokens=10,
        generated=3,
    )
    receipt = host.receipt(stats)
    assert receipt["prefill"]["joules"] == 6
    assert receipt["prefill"]["joules_per_token"] == 0.6
    assert receipt["decode"]["joules"] == 18
    assert receipt["decode"]["joules_per_token"] == 6
    assert receipt["decode"]["extrapolated_s"] == 0.5
    assert receipt["decode"]["gpu_watts_mean"] == 10
    assert host.window(8, 10, 1)["joules"] is None
    assert host.window(10, 15, 1)["joules"] is None
    assert host.window(10, 11, 0)["joules_per_token"] is None
    host.record(receipt)
    assert (
        'yunshu_request_energy_joules_total{phase="decode"} 18.0' in host.prometheus()
    )


def test_unknown_power_and_gaps_never_become_zero():
    host = sampler.HostSampler()
    bad = reading()
    bad.watts.pop("DRAM")
    bad.watts["GPU Energy"] = float("nan")
    host.publish(bad, 10, {}, [])
    assert host.snapshot()["watts"]["gpu"] is None
    assert host.window(9, 10, 2)["joules"] is None
    host.publish(reading(), 12, {}, [300, 600])
    assert host.window(9, 12, 2)["joules"] is None
    assert "yunshu_gpu_watts 10.0" in host.prometheus()


def test_sampler_worker_owns_native_lifecycle_and_degrades():
    thread_names = []
    closed = []

    class Energy:
        def __init__(self):
            thread_names.append(threading.current_thread().name)

        def read(self):
            raise RuntimeError("fake counter failure")

        def close(self):
            closed.append(True)

    host = sampler.HostSampler(
        0.1, Energy, lambda: (_ for _ in ()).throw(RuntimeError("no HID")), lambda: []
    )
    host.start()
    # wait for the first failed reading instead of a fixed 0.15 s: the hosted release runner took longer (0.1.9 release)
    deadline = time.monotonic() + 10
    while (
        host.snapshot().get("reason") != "fake counter failure"
        and time.monotonic() < deadline
    ):
        time.sleep(0.02)
    host.close()
    assert thread_names == ["yunshu-host-telemetry"]
    assert closed == [True]
    assert host.snapshot()["reason"] == "fake counter failure"
    host.close()


class FakeCF:
    def __init__(self):
        self.released = []

    def CFRelease(self, ref):
        self.released.append(ref)

    def CFArrayGetCount(self, ref):
        return 1

    def CFArrayGetValueAtIndex(self, ref, index):
        return "service"


@pytest.mark.parametrize("fail", [False, True])
def test_hid_releases_service_property_event_on_failure(monkeypatch, fail):
    cf = FakeCF()

    def value(*args):
        if fail:
            raise RuntimeError("fake HID failure")
        return 70

    iok = SimpleNamespace(
        IOHIDEventSystemClientCopyServices=lambda client: "services",
        IOHIDServiceClientCopyProperty=lambda *args: "property",
        IOHIDServiceClientCopyEvent=lambda *args: "event",
        IOHIDEventGetFloatValue=value,
    )
    monkeypatch.setattr(apple, "_LIBS", (cf, iok, None))
    monkeypatch.setattr(apple, "_str", lambda ref: "tdie0")
    temp = apple.TemperatureSampler.__new__(apple.TemperatureSampler)
    temp._lock = threading.Lock()
    temp._client, temp._product = "client", "product"
    if fail:
        with pytest.raises(RuntimeError, match="fake HID"):
            temp.read()
    else:
        assert temp.read() == {"tdie0": 70}
    assert cf.released == ["property", "event", "services"]
    temp.close()
    temp.close()
    assert cf.released[-2:] == ["product", "client"]


def test_failed_delta_advances_baseline_and_releases(monkeypatch):
    cf = FakeCF()
    ior = SimpleNamespace(
        IOReportCreateSamples=lambda *a: 2, IOReportCreateSamplesDelta=lambda *a: None
    )
    monkeypatch.setattr(apple, "_LIBS", (cf, None, ior))
    energy = apple.EnergySampler.__new__(apple.EnergySampler)
    energy._lock = threading.Lock()
    energy._sub, energy._key, energy._prev, energy._subbed, energy._t = (
        3,
        4,
        1,
        apple._vp(5),
        0,
    )
    with pytest.raises(RuntimeError, match="Delta"):
        energy.read()
    assert cf.released == [1]
    energy.close()
    energy.close()
    assert cf.released == [1, 2, 3, 5, 4]


@pytest.mark.parametrize("unit,scale", [("mJ", 1e-3), ("uJ", 1e-6), ("nJ", 1e-9)])
def test_ioreport_unit_conversion(monkeypatch, unit, scale):
    cf = FakeCF()
    cf.CFDictionaryGetValue = lambda *a: "channels"
    ior = SimpleNamespace(
        IOReportChannelGetGroup=lambda ch: "Energy Model",
        IOReportChannelGetChannelName=lambda ch: "GPU Energy",
        IOReportChannelGetUnitLabel=lambda ch: unit,
        IOReportSimpleGetIntegerValue=lambda *a: 2000,
    )
    monkeypatch.setattr(apple, "_LIBS", (cf, None, ior))
    monkeypatch.setattr(apple, "_str", lambda ref: ref)
    energy = apple.EnergySampler.__new__(apple.EnergySampler)
    energy._key = 1
    assert energy._parse(None, 2).gpu_watts == 1000 * scale


def test_cli_unknown_view():
    from yunshu_cli import top_data, top_view

    snap = top_data.Snapshot(t=0.0, host={"telemetry": sampler.unknown("off")})
    (line,) = top_view._power(snap, 120)
    assert "unknown" in line.plain and "0.0W" not in line.plain
    assert top_view._power(top_data.Snapshot(t=0.0), 120) == []


def test_host_cache_keeps_os_fields_but_refreshes_telemetry(monkeypatch):
    from yunshu_gateway import host_state

    host = sampler.HostSampler()
    monkeypatch.setattr(sampler, "_SERVICE", host)
    monkeypatch.setattr(
        host_state, "_CACHED", {"object": "yunshu.host", "thermal": {"state": "normal"}}
    )
    monkeypatch.setattr(host_state, "_EXPIRES", float("inf"))
    host.publish(reading(), 10, {}, [300, 600])
    assert host_state.snapshot()["telemetry"]["watts"]["gpu"] == 10
    changed = reading()
    changed.watts["GPU Energy"] = 20
    host.publish(changed, 11, {}, [300, 600])
    assert host_state.snapshot()["telemetry"]["watts"]["gpu"] == 20
    assert host_state.snapshot()["thermal"] == {"state": "normal"}


def test_gateway_receipt_runstats_recent_and_counter(monkeypatch):
    from yunshu_gateway import x_yunshu as x

    host = sampler.HostSampler()
    host.publish(reading(), 10, {}, [300, 600])
    host.publish(reading(), 11, {}, [300, 600])
    monkeypatch.setattr(sampler, "_SERVICE", host)
    monkeypatch.setattr(x, "registry", type(x.registry)())
    stats = SimpleNamespace(
        t_admit=9,
        t_submit=9,
        t_prefill_end=10,
        t_first=10,
        t_last=11,
        prompt_tokens=20,
        cached_tokens=0,
        generated=2,
        spec_mode=None,
        cache_tier=None,
        cache_reload_ms=None,
        latency_marks={},
    )
    info = x.RequestInfo(
        "energy-fixture",
        "POST",
        "/v1/chat/completions",
        arrived=9,
        gen=SimpleNamespace(stats=stats),
    )
    out = x.build_stats(info)
    assert out["energy"]["decode"]["joules"] == 12
    assert stats.energy == out["energy"]
    x.record_done(info, out)
    assert x.registry.last()["energy"] == out["energy"]
    assert host._total == {"prefill": 12, "decode": 12}
    host.prometheus()
    host.prometheus()
    assert host._total == {"prefill": 12, "decode": 12}


def test_failed_energy_constructor_releases_all_temporaries(monkeypatch):
    cf = FakeCF()
    owned = []

    def create(*args):
        owned.append(len(owned) + 1)
        return owned[-1]

    cf.CFStringCreateWithCString = create

    def channels(group, subgroup, *args):
        return None if subgroup else create()

    ior = SimpleNamespace(IOReportCopyChannelsInGroup=channels)
    monkeypatch.setattr(apple, "_LIBS", (cf, None, ior))
    with pytest.raises(RuntimeError, match="GPU Stats"):
        apple.EnergySampler()
    assert sorted(cf.released) == owned


@pytest.mark.parametrize(
    "states",
    [
        [("OFF", -25), ("P1", 75)],
        [(None, 25), ("P1", 75)],
        [("OFF", float("nan")), ("P1", 75)],
    ],
)
def test_invalid_gpu_residency_is_unknown_with_reason(states):
    host = sampler.HostSampler()
    invalid = reading()
    invalid.gpu_states = states
    host.publish(invalid, 10, {}, [300])
    gpu = host.snapshot()["gpu"]
    assert gpu["frequency_mhz"] is None and gpu["active_residency_ratio"] is None
    assert gpu["reason"]
    assert host.snapshot()["watts"]["gpu"] == 10


def test_thread_start_failure_never_prevents_gateway_start(monkeypatch):
    class Thread:
        def __init__(self, **kwargs):
            pass

        def start(self):
            raise RuntimeError("thread resources exhausted")

    monkeypatch.setattr(sampler.threading, "Thread", Thread)
    host = sampler.HostSampler()
    host.start()
    assert host.snapshot()["state"] == "unknown"
    assert "thread resources exhausted" in host.snapshot()["reason"]
    host.close()


def test_short_unobserved_phase_never_invents_zero_joules():
    host = sampler.HostSampler()
    result = host.window(10, 10.001, 1)
    assert result["state"] == "unknown" and result["joules"] is None
    assert result["coverage_ratio"] == 0
    host.publish(reading(0.0005), 10.001, {}, [300, 600])
    result = host.window(10, 10.001, 1)
    assert result["joules"] is None and result["coverage_ratio"] < 1


def test_native_capture_clock_is_not_shifted_by_parser_work(monkeypatch):
    cf = FakeCF()
    ior = SimpleNamespace(
        IOReportCreateSamples=lambda *a: 2, IOReportCreateSamplesDelta=lambda *a: 3
    )
    monkeypatch.setattr(apple, "_LIBS", (cf, None, ior))
    now = [12.0]
    monkeypatch.setattr(apple.time, "perf_counter", lambda: now[0])
    energy = apple.EnergySampler.__new__(apple.EnergySampler)
    energy._lock = threading.Lock()
    energy._sub, energy._key, energy._prev, energy._subbed, energy._t = (
        10,
        20,
        1,
        apple._vp(5),
        10,
    )

    def parse(delta, seconds):
        now[0] = 99.0
        return apple.EnergyReading(seconds)

    energy._parse = parse
    result = energy.read()
    assert result.t_end == 12.0 and result.seconds == 2.0
    assert energy._t == 12.0
    energy.close()


def test_m5_reserved_zero_residency_states_do_not_hide_known_clocks():
    # M5 diagnostic job1008-125716: P1..P15, pmgr has13 active frequencies.
    clocks = [338, 486, 636, 796, 888, 988, 1084, 1182, 1278, 1374, 1470, 1578, 1620]
    states = [("OFF", 100), ("P1", 200), *[(f"P{i}", 0) for i in range(2, 16)]]
    assert sampler.frequency(states, clocks) == (338, None)
    states[-1] = ("P15", 1)
    mhz, reason = sampler.frequency(states, clocks)
    assert mhz is None and "no qualified frequency" in reason


def test_top_power_line_shows_the_measured_values():
    from yunshu_cli import top_data, top_view

    host = {
        "telemetry": {
            "watts": {"cpu": 3.24, "gpu": 12.5},
            "gpu": {"frequency_mhz": 1296, "active_residency_ratio": 0.85},
            "temperature": {"die_max_c": 61.2},
        }
    }
    (line,) = top_view._power(top_data.Snapshot(t=0.0, host=host), 120)
    assert line.plain == "Power   CPU 3.2W GPU 12.5W  gpu 1296 MHz 85%  die 61.2C"


def test_sampler_reopens_a_sensor_that_failed_to_open_or_stopped_reading(monkeypatch):
    from yunshu_engine.telemetry import sampler as sm

    monkeypatch.setattr(sm, "RETRY_FIRST_S", 0.0)
    opened, closed, published = [], [], []

    class Reader:
        def __init__(self, broken):
            self.broken = broken

        def read(self):
            if self.broken:
                raise OSError("subscription lost")
            return object()

        def close(self):
            closed.append(self)

    def energy():
        opened.append(1)
        if len(opened) == 1:
            raise OSError("IOReport not ready")
        return Reader(broken=len(opened) == 2)

    def temperature():
        raise OSError("no HID")

    def table():
        raise OSError("no pmgr")

    host = sm.HostSampler(0.1, energy, temperature, table)

    def publish(reading, end, temps, freq):
        published.append((temps, freq))
        host._stop.set()

    host.publish = publish
    waits = []
    monkeypatch.setattr(
        host._stop, "wait", lambda t: waits.append(t) or host._stop.is_set()
    )
    host._run()

    assert len(opened) == 3  # failed open, broken reader, working reader
    assert len(closed) == 2  # the broken one after its failures, the good one at exit
    assert waits.count(0.1) == len(waits) >= sm.READ_FAILURES_BEFORE_REOPEN + 2
    assert published == [({"state": "unknown", "reason": "no HID"}, [])]


def test_sampler_retry_delay_doubles_up_to_the_cap():
    from yunshu_engine.telemetry import sampler as sm

    opened_at = []
    clock = [0.0]

    def factory():
        opened_at.append(clock[0])
        raise OSError("down")

    sensor = sm._Sensor(factory)
    while clock[0] < 400:
        assert sensor.get(clock[0]) is None and sensor.reason == "down"
        clock[0] += 1.0
    gaps = [b - a for a, b in zip(opened_at, opened_at[1:], strict=False)]
    assert gaps[:7] == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0]
    assert set(gaps[6:]) == {sm.RETRY_MAX_S}


def test_a_temperature_reader_that_breaks_after_opening_is_opened_again(monkeypatch):
    from yunshu_engine.telemetry import sampler as sm

    monkeypatch.setattr(sm, "RETRY_FIRST_S", 0.0)
    opened, closed = [], []

    class Reader:
        def die_summary(self):
            if len(opened) == 1:
                raise OSError("HID client lost")
            return {"die_max_c": 50.0}

        def close(self):
            closed.append(self)

    def factory():
        opened.append(1)
        return Reader()

    sensor = sm._Sensor(factory)
    readings = []
    for _ in range(sm.READ_FAILURES_BEFORE_REOPEN + 1):
        sensor.get(time.monotonic())  # the clock drop() reads
        readings.append(sm.HostSampler._temperatures(sensor))
    assert len(opened) == 2 and len(closed) == 1
    assert readings[-1] == {"state": "ok", "die_max_c": 50.0}


def test_an_empty_frequency_table_is_not_asked_for_again_every_tick():
    from yunshu_engine.telemetry import sampler as sm

    asked = []
    host = sm.HostSampler(0.1, table_factory=lambda: asked.append(1) or [])
    table = sm._Sensor(host._frequency_table)
    for tick in range(100):
        assert table.get(tick * 1.0) is None
    assert len(asked) == 7  # 0, 1, 3, 7, 15, 31, 63 seconds
