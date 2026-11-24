"""MS-139: every failed job names a reason; gpuq's own closing lines never stand in for one (T0)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import costs  # noqa: E402

GPUQ = "\ngpuq: failed rc=1 after 5s (0 pauses, 0s paused)\ngpuq: CPU quiet; foreign CPU max=285.2%\n"


def cause(tmp_path, body, rc=1):
    (tmp_path / "j1.log").write_text(body)
    return costs._cause(tmp_path, {"id": "j1", "rc": rc})


def test_a_job_with_no_known_cause_names_its_last_output_line(tmp_path):
    got = cause(
        tmp_path, "starting\n" + 'result {"ok": false, "texts": ["Dog"]}' + GPUQ
    )
    assert got.startswith("rc=1, last output:") and "texts" in got and "gpuq" not in got
    assert cause(tmp_path, GPUQ) == "rc=1, last output: empty log"


def test_a_cause_above_the_gpuq_trailer_is_found_and_a_quiet_gate_is_named(tmp_path):
    assert cause(tmp_path, "x\nTraceback\nValueError: bad\n" + GPUQ).startswith(
        "ValueError"
    )
    assert (
        cause(tmp_path, "r0.jsonl: 89.09% foreign, holders ['node']\n" + GPUQ, rc=3)
        == "host not quiet (foreign CPU holders)"
    )
