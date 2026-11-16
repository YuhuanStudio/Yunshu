"""Probe arguments/verdict CPU preflight before any 27B slot."""

import importlib.util
from pathlib import Path

import pytest


def probe():
    path = Path(__file__).resolve().parents[2] / "scripts/research/telemetry_probe.py"
    spec = importlib.util.spec_from_file_location("telemetry_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_probe_dry_run(tmp_path):
    module = probe()
    module.main(
        ["--out", str(tmp_path / "result.json"), "--model", "fake", "--dry-run"]
    )
    assert '"complete": "dry-run"' in (tmp_path / "result.json").read_text()


def test_probe_verdict_fixture():
    module = probe()
    sample = {
        "telemetry": {
            "state": "ok",
            "watts": {"gpu": 30},
            "gpu": {"frequency_mhz": 900},
            "temperature": {"die_max_c": 60},
        }
    }
    result = {"energy": {"decode": {"joules": 20}}}
    assert module.validate([sample], result)["gpu_peak_watts"] == 30
    with pytest.raises(RuntimeError, match="missing telemetry"):
        module.validate([sample], {})


def test_probe_retains_closing_interval_after_fast_request(tmp_path, monkeypatch):
    import io
    import json
    import sys
    from types import SimpleNamespace

    module = probe()
    clock = [0.0]
    submitted = [None]
    killed = []

    class Server:
        def __init__(self, *args):
            self.model, self.url, self.log = (
                "fake",
                "http://fake",
                tmp_path / "server.log",
            )
            self.log.write_text("fake")

        def kill(self):
            killed.append(True)

    class Future:
        def done(self):
            return clock[0] - submitted[0] >= 0.2

        def result(self):
            return {"energy": {"decode": {"joules": 1}}}

    class Pool:
        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, *args):
            submitted[0] = clock[0]
            return Future()

    def response(*args, **kwargs):
        active = 1 <= clock[0] - submitted[0] < 2
        host = {
            "telemetry": {
                "state": "ok",
                "watts": {"gpu": 30 if active else 0},
                "gpu": {"frequency_mhz": 900 if active else None},
                "temperature": {"die_max_c": 60},
            }
        }
        return io.BytesIO(json.dumps(host).encode())

    monkeypatch.setitem(
        sys.modules,
        "tfbench",
        SimpleNamespace(
            Srv=Server, send=lambda *a: None, engaged_spec_mode=lambda *a: "off"
        ),
    )
    # Keep the fake clock/pool/HTTP local to this probe. The stdlib modules are
    # shared with background workers from unrelated tests; mutating their functions
    # can advance this clock/reset submitted while the probe is still sampling.
    import time as real_time

    real_sleep = real_time.sleep
    real_perf_counter = real_time.perf_counter
    monkeypatch.setattr(
        module,
        "concurrent",
        SimpleNamespace(futures=SimpleNamespace(ThreadPoolExecutor=Pool)),
    )
    monkeypatch.setattr(
        module,
        "time",
        SimpleNamespace(
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
            perf_counter=lambda: clock[0],
        ),
    )
    monkeypatch.setattr(
        module,
        "urllib",
        SimpleNamespace(
            request=SimpleNamespace(
                Request=module.urllib.request.Request, urlopen=response
            )
        ),
    )
    assert real_time.sleep is real_sleep and real_time.perf_counter is real_perf_counter
    out = tmp_path / "result.json"
    module.main(["--out", str(out), "--model", "fake", "--tokens", "32"])
    result = json.loads(out.read_text())
    assert result["complete"] is True and result["summary"]["gpu_peak_watts"] == 30
    assert killed == [True]


def test_no_model_diagnostic_extracts_nested_tables_and_dry_run(tmp_path):
    import struct

    path = (
        Path(__file__).resolve().parents[2] / "scripts/research/telemetry_channels.py"
    )
    spec = importlib.util.spec_from_file_location("telemetry_channels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    nodes = [
        {
            "IORegistryEntryName": "pmgr",
            "IORegistryEntryChildren": [
                {
                    "IORegistryEntryName": "pmgr-child",
                    "voltage-states9": struct.pack("<II", 900000000, 1),
                }
            ],
        }
    ]
    assert module.pmgr_tables(nodes) == [
        {"name": "pmgr-child", "pairs": [(900000000, 1)]}
    ]
    out = tmp_path / "diagnostic.json"
    module.main(["--out", str(out), "--dry-run"])
    assert '"dry-run"' in out.read_text()


def test_host_telemetry_is_opt_in():
    """The 27B A/B showed a small follow-up TTFT cost with the sampler on."""
    from yunshu_engine import settings

    assert settings.get("YUNSHU_TELEMETRY") == "off"
