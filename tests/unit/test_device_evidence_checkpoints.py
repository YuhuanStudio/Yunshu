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


def test_only_changed_results_are_stamped(tmp_path):
    de = _mod()
    out = tmp_path / "out"
    out.mkdir()
    unchanged = out / "unchanged.json"
    unchanged.write_text('{"old": true}')
    before = de.snapshot_outputs([out, unchanged])
    result = out / "result.json"
    result.write_text('{"ok": true}')
    for name in ("home", "cache", "model", "nested"):
        folder = out / name
        folder.mkdir()
        (folder / "data.json").write_text('{"data": true}')
    de.stamp_output(out, "m5", before=before)
    de.stamp_output(unchanged, "m5", before=before)
    assert json.loads(result.read_text())["device"] == "m5"
    assert json.loads(unchanged.read_text()) == {"old": True}
    for name in ("home", "cache", "model"):
        path = out / name / "data.json"
        assert json.loads(path.read_text()) == {"data": True}
    assert json.loads((out / "nested" / "data.json").read_text())["device"] == "m5"


def test_weights_above_output_do_not_protect_results(tmp_path):
    de = _mod()
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    out = tmp_path / "cache" / "model" / "job"
    out.mkdir(parents=True)
    result = out / "rep" / "result.json"
    result.parent.mkdir()
    result.write_text('{"ok": true}')
    de.stamp_output(out, "m3", job_id="job-1")
    assert json.loads(result.read_text())["device"] == "m3"
    receipt = json.loads((out / "gpuq_device.json").read_text())
    assert receipt["job_id"] == "job-1"
    assert receipt["files"][0]["path"] == "rep/result.json"


def test_unstamped_evidence_requires_matching_receipt(tmp_path):
    import hashlib

    import pytest

    de = _mod()
    result = tmp_path / "r.json"
    result.write_text('{"tps": 10}')
    with pytest.raises(ValueError, match="r.json"):
        de.evidence_device(result)
    with pytest.raises(ValueError, match="no device"):
        de.require_same_device([{"tps": 10}], performance=True)
    with pytest.raises(ValueError, match="no device"):
        de.require_same_device([{"tps": 10}, {"device": "m5"}], performance=True)
    receipt = {
        "device": "m3",
        "files": [
            {
                "path": "r.json",
                "sha256": hashlib.sha256(result.read_bytes()).hexdigest(),
            }
        ],
    }
    (tmp_path / "gpuq_device.json").write_text(json.dumps(receipt))
    assert de.evidence_device(result) == "m3"
    with pytest.raises(ValueError, match="M3 portability"):
        de.require_same_device(
            [{"device": de.evidence_device(result)}], performance=True
        )
    result.write_text('{"tps": 11}')
    with pytest.raises(ValueError, match="r.json"):
        de.evidence_device(result)


def test_a_job_that_wrote_nothing_still_shows_it(tmp_path):
    import sys

    sys.path.insert(0, str(REPO / "scripts/dev"))
    from gpuq_digest import output_problem

    de = _mod()
    empty, missing = tmp_path / "empty", tmp_path / "missing"
    empty.mkdir()
    for out in (empty, missing):
        de.stamp_output(out, "m3")
    assert output_problem(empty) == "empty dir"
    assert output_problem(missing) == "missing"
