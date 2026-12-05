"""power.PowerSampler / summarize / flush: per-cell SoC CPU+GPU energy, labelled, optional, never raising."""

import json
import time
from types import SimpleNamespace

from yunshu_verify import power


class FakeEnergy:
    def __init__(self):
        self.closed = False
        self.n = 0

    def read(self):
        self.n += 1
        return SimpleNamespace(
            seconds=1.0,
            watts={"CPU Energy": 10.0},
            gpu_watts=30.0,
            gpu_active_fraction=lambda: 0.5,
            gpu_states=[("OFF", 50), ("P1", 25), ("P2", 25)],
        )

    def close(self):
        self.closed = True


def test_sampler_attributes_samples_to_the_current_cell_and_closes():
    notes = {"current_cell": "cell_a"}
    fake = FakeEnergy()
    s = power.PowerSampler(notes=notes, factory=lambda: fake, interval=0.01)
    assert s.start()
    time.sleep(0.15)
    notes["current_cell"] = "cell_b"
    time.sleep(0.15)
    samples = s.stop()
    assert fake.closed and s.error is None
    cells = {x["cell"] for x in samples}
    assert cells == {"cell_a", "cell_b"}


def test_summarize_energy_is_watts_times_seconds_for_cpu_plus_gpu():
    rows = [
        {
            "cell": "c",
            "seconds": 1.0,
            "cpu_w": 10.0,
            "gpu_w": 30.0,
            "gpu_active": 0.5,
            "gpu_states": [["OFF", 1], ["P1", 1]],
        },
        {
            "cell": "c",
            "seconds": 2.0,
            "cpu_w": 20.0,
            "gpu_w": 40.0,
            "gpu_active": 1.0,
            "gpu_states": [["P1", 2]],
        },
        {
            "cell": None,
            "seconds": 1.0,
            "cpu_w": None,
            "gpu_w": None,
            "gpu_active": None,
            "gpu_states": [],
        },
    ]
    t = power.summarize(rows)
    c = t["c"]
    assert c["soc_energy_j"] == 40 + 2 * 60
    assert abs(c["cpu_w_mean"] - (10 + 40) / 3) < 1e-9
    assert c["gpu_w_max"] == 40.0
    assert abs(c["gpu_active_mean"] - (0.5 + 2.0) / 3) < 1e-9
    assert c["gpu_state_share"] == {"OFF": 0.25, "P1": 0.75}
    assert t["(no cell)"]["cpu_w_mean"] is None and t["(no cell)"]["soc_energy_j"] == 0


def test_unavailable_source_records_the_reason_and_writes_nothing(tmp_path):
    def boom():
        raise RuntimeError("IOReport is unavailable on this host")

    s = power.PowerSampler(factory=boom)
    assert s.start() is False and "unavailable" in s.error
    assert s.stop() == []
    assert power.flush([], tmp_path, run_id="r", source="session", model="m") == 0
    assert not (tmp_path / "diag").exists()


def test_flush_writes_labelled_summary_then_raw_samples(tmp_path):
    samples = [
        {
            "ts": 1.0,
            "cell": "c",
            "seconds": 1.0,
            "cpu_w": 1.0,
            "gpu_w": 2.0,
            "gpu_active": 0.1,
            "gpu_states": [],
        }
    ]
    assert power.flush(samples, tmp_path, run_id="r1", source="session", model="m") == 1
    lines = [
        json.loads(x)
        for x in (tmp_path / "diag" / "r1.power.jsonl").read_text().splitlines()
    ]
    assert lines[0]["kind"] == "power_summary" and lines[0]["public"] is False
    assert lines[0]["label"] == "SoC CPU+GPU energy (excludes DRAM/SSD/fans)"
    assert lines[0]["cells"]["c"]["soc_energy_j"] == 3.0
    assert lines[1]["kind"] == "power" and lines[1]["cell"] == "c"
