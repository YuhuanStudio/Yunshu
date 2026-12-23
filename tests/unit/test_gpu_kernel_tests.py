"""The one job for the gated kernel tests (scripts/dev/gpu_kernel_tests.py): it finds them, and a skip fails it."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "gpu_kernel_tests",
    Path(__file__).resolve().parents[2] / "scripts/dev/gpu_kernel_tests.py",
)
gk = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gk)


def test_the_gated_files_are_found_by_their_marks():
    found = {Path(f).name for f in gk.gated_files()}
    assert {
        "test_tree_attention_fused_parity.py",
        "test_packed_linear.py",
        "test_int8_tile_kernel.py",
        "test_nax_prefill.py",
        "test_qsa_sparse_prefill.py",
        "test_sdpa_chunk.py",
        "test_round_driver_int8_dflash.py",
        "test_qwen4_moe_prefill.py",
    } <= found
    assert "test_m5_gpu_gate.py" not in found


def test_a_skip_is_a_failure_and_is_named(tmp_path):
    report = tmp_path / "junit.xml"
    report.write_text(
        '<testsuites><testsuite><testcase classname="t" name="a"/>'
        '<testcase classname="t" name="b"><skipped type="pytest.skip" message="needs M5"/></testcase>'
        '<testcase classname="t" name="c"><skipped type="pytest.xfail" message="known"/></testcase>'
        "</testsuite></testsuites>"
    )
    ran, skipped, failed = gk.read_junit(report)
    assert (ran, skipped, failed) == (2, [("t::b", "needs M5")], [])
    ok, text = gk.verdict(ran, skipped, failed)
    assert not ok and "SKIPPED t::b: needs M5" in text
    assert gk.verdict(ran, skipped, failed, allowed={"t::b": "why"})[0]
    assert not gk.verdict(0, [], [])[0]


def test_outside_the_queue_it_refuses(monkeypatch):
    monkeypatch.delenv("GPUQ_JOB_ID", raising=False)
    assert gk.main([]) == 2
