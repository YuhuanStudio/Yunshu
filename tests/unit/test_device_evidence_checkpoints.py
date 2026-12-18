"""gpuq's output stamping never writes into a model checkpoint (12-18: conversion and tiny-build jobs whose --out is a
model directory got device keys in config.json / the weight index / tokenizer files, and the 4-bit ATD failed to load)."""

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "device_evidence", REPO / "scripts/research/device_evidence.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_checkpoint_dir_is_not_stamped_but_results_are(tmp_path):
    de = _mod()
    ckpt = tmp_path / "out" / "model-8bit"
    ckpt.mkdir(parents=True)
    (ckpt / "model.safetensors").write_bytes(b"\0" * 8)
    for name in (
        "config.json",
        "model.safetensors.index.json",
        "tokenizer_config.json",
    ):
        (ckpt / name).write_text(json.dumps({"a": 1}))
    result = tmp_path / "out" / "parity.json"
    result.write_text(json.dumps({"rows": [{"ok": True}]}))

    de.stamp_output(tmp_path / "out", "m5")
    de.stamp_output(
        ckpt / "config.json", "m5"
    )  # a single checkpoint file named directly is skipped too

    for name in (
        "config.json",
        "model.safetensors.index.json",
        "tokenizer_config.json",
    ):
        assert json.loads((ckpt / name).read_text()) == {"a": 1}
    stamped = json.loads(result.read_text())
    assert stamped["execution_device"] == "m5"
    assert stamped["rows"][0]["execution_device"] == "m5"


def test_json_file_holding_json_lines_is_stamped_not_failed(tmp_path):
    # 12-19: a probe wrote rows to int8ab-on.json; json.loads raised "Extra data" and gpuq marked the finished job failed
    de = _mod()
    out = tmp_path / "rows.json"
    out.write_text('{"type": "start"}\n{"type": "complete", "success": true}\n')
    de.stamp_output(out, "m5")
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["type"] for r in rows] == ["start", "complete"]
    assert all(r["execution_device"] == "m5" for r in rows)
