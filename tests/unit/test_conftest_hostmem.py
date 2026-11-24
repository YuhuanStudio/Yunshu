"""A unit test never depends on the machine's swap: sample() is a quiet host by default, real when marked, and a swapping host still stops a
session when a test says so (T0)."""

from __future__ import annotations

import pytest

from yunshu_verify import hostmem, runner
from yunshu_verify.executors import Ctx
from yunshu_verify.spec import Cell


def test_default_sample_is_a_quiet_host():
    s = hostmem.sample()
    assert s["swap_gb"] == 0.0 and s["avail_gb"] >= 16.0


def test_a_run_argument_still_parses_what_it_is_given():
    out = hostmem.sample(
        run=lambda cmd: (
            "vm.swapusage: total = 1.00G  used = 2.00G  free = 0.00M"
            if cmd[0] == "sysctl"
            else "Swapouts: 7.\n"
        )
    )
    assert out["swap_gb"] == 2.0 and out["swapouts"] == 7


@pytest.mark.real_hostmem
def test_marked_test_reads_the_real_host():
    assert hostmem.sample()["swap_gb"] is not None


def test_a_swapping_host_set_by_the_test_still_makes_cells_infra(monkeypatch):
    from yunshu_verify import executors

    monkeypatch.setattr(executors, "executor", lambda kind: lambda c, ctx: None)
    n = iter([1.0, 20.0])
    monkeypatch.setattr(
        hostmem,
        "sample",
        lambda: {"t": 0.0, "swap_gb": next(n), "avail_gb": 3.0, "swapouts": 1},
    )
    plan = runner.Plan(
        [Cell("a", ("x",), "L1", "http_case"), Cell("b", ("x",), "L1", "http_case")], []
    )
    assert runner.execute(
        plan, Ctx(), lambda e: None, run_id="r", session_id="s", model="m"
    ) == ["PASS", "INFRA"]
