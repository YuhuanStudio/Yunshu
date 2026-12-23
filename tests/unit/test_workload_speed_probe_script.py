"""CPU check of scripts/research/workload_speed_probe.py (no server, no model)."""

import importlib.util

from tests.support.harness_path import harness_path

spec = importlib.util.spec_from_file_location(
    "workload_speed_probe", harness_path("workload_speed_probe.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_json_cells_ask_for_the_schema_and_greedy_sets_temperature_zero():
    assert mod.payload("json", "p", 0.0)["response_format"]["type"] == "json_schema"
    assert mod.payload("en", "p", 0.0)["temperature"] == 0.0
    assert "temperature" not in mod.payload("zh", "p", None)


def test_summary_counts_drafting_per_cell():
    reply = {
        "usage": {"completion_tokens": 10},
        "choices": [{"finish_reason": "stop"}],
        "x_yunshu": {
            "decode_tps": 50.0,
            "speculative": {"drafted": 4, "accepted": 3, "mode": "mtp"},
        },
    }
    text = mod.summary([mod.row("zh", "greedy", reply)] * 2)
    assert "tok/s 50.0" in text and "drafted 8 accepted 6" in text
