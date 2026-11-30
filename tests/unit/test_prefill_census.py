"""prefill_census: the pure parts (kernel mix, log parsing) and the --stock option of metalrt_step_profile."""

import importlib.util
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "scripts/research"


def _load(name):
    sys.path.insert(0, str(R))
    spec = importlib.util.spec_from_file_location(name, R / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_summarize_counts_nax():
    m = _load("prefill_census")
    prof = {
        "top": [
            {"name": "steel_nax_gemm_x", "count": 10},
            {"name": "rms_norm", "count": 4},
            {"name": "gather_NAX_mm", "count": 2},
        ]
    }
    s = m.summarize(prof)
    assert (s["nax_dispatches"], s["other_dispatches"]) == (12, 4)
    assert s["nax_kernels"] == ["gather_NAX_mm", "steel_nax_gemm_x"]


def test_parse_census_lines():
    m = _load("prefill_census")
    text = (
        "noise\n"
        + m.PREFIX
        + json.dumps({"kind": "chunk", "rows": 256})
        + "\n"
        + m.PREFIX
        + json.dumps({"kind": "capture", "dispatches": 3, "rows": 256, "profile": {}})
        + "\n"
    )
    chunks, caps = m.parse_census_lines(text)
    assert len(chunks) == 1 and caps[0]["dispatches"] == 3


def test_step_profile_stock_flag():
    m = _load("metalrt_step_profile")
    a = m.parse_args(
        [
            "dense",
            "--model",
            "/x",
            "--stock",
            "--rows",
            "1",
            "6",
            "--out",
            "/tmp/o.jsonl",
        ]
    )
    assert a.stock and a.rows == [1, 6]
    assert not m.parse_args(["dense", "--model", "/x", "--out", "/tmp/o.jsonl"]).stock


def test_served_window_lines():
    m = _load("served_window")
    text = "noise\nINFO x: GPU window (40 rounds): wall 38.0 ms/round, busy 31.0\nGET /x\nINFO Host time by segment (ms/round): {}\n"
    assert len(m.window_lines(text)) == 2
