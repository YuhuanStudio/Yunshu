"""The fast/slow attribution pilot: fake servers and samplers, no GPU."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from tests.support.harness_path import harness_path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
spec = importlib.util.spec_from_file_location(
    "speedstate_pilot", harness_path("speedstate_pilot.py")
)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class FakeClient:
    def get(self, path, timeout=None):
        class R:
            status_code = 200

            def json(self):
                return {"wired": 1}

        return R()


class FakeServer:
    model_id = "m"
    stopped = False

    def __init__(self, log):
        self.log = log

    def wait_ready(self):
        pass

    def client(self):
        return FakeClient()

    def stop(self):
        FakeServer.stopped = True


class FakeSampler:
    count = 0

    def __init__(self, client, model, workloads, decode_tokens):
        FakeSampler.count += 1
        self.slow = FakeSampler.count % 2 == 0

    def sample(self, w, nonce):
        return {
            "ttft_ms": 195.0 if self.slow else 148.0,
            "cached": 8000,
            "decode_tps": 70.0,
            "wall_ms": 1.0,
            "prompt_tokens": 8192,
        }


def test_classify_splits_fast_and_slow_processes():
    c = pilot.classify({"a": [148, 150], "b": [195, 199], "c": [149]})
    assert c == {"a": "fast", "b": "slow", "c": "fast"}


def test_pilot_records_every_process_and_stops_servers(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "host_state", lambda: {})
    monkeypatch.setattr(pilot.ps, "Sampler", FakeSampler)
    out = tmp_path / "o.jsonl"
    rc = pilot.main(
        ["--model", "x", "--out", str(out), "--plan", "solo,pair", "--samples", "2"],
        factory=FakeServer,
    )
    assert rc == 0 and FakeServer.stopped
    events = [json.loads(x) for x in out.read_text().splitlines()]
    assert [e["t"] for e in events].count("sample") == 3 * 2 * 2
    assert events[-1]["t"] == "classes" and set(events[-1]["classes"].values()) == {
        "fast",
        "slow",
    }


def test_pilot_exits_nonzero_when_a_sample_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "host_state", lambda: {})

    class Boom(FakeSampler):
        def sample(self, w, nonce):
            raise RuntimeError("cached 0")

    monkeypatch.setattr(pilot.ps, "Sampler", Boom)
    out = tmp_path / "o.jsonl"
    rc = pilot.main(
        ["--model", "x", "--out", str(out), "--plan", "solo", "--samples", "1"],
        factory=FakeServer,
    )
    assert rc == 1 and FakeServer.stopped
    assert json.loads(out.read_text().splitlines()[-1])["t"] == "error"


def test_mix_mode_logs_apc_tiers_and_every_workload(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "host_state", lambda: {})
    monkeypatch.setattr(pilot.ps, "Sampler", FakeSampler)
    out = tmp_path / "o.jsonl"
    rc = pilot.main(
        [
            "--model",
            "x",
            "--out",
            str(out),
            "--plan",
            "pair",
            "--samples",
            "4",
            "--mix",
        ],
        factory=FakeServer,
    )
    events = [json.loads(x) for x in out.read_text().splitlines()]
    names = {e["workload"] for e in events if e["t"] == "sample"}
    assert rc == 0 and {"ttft_prefix@8k", "ttft_warm@8k", "decode:prose"} <= names
    assert [e["t"] for e in events].count("apc") == 2 * 2
