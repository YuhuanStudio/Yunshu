"""CPU tests for the Qwen4 oMLX engagement counters (kernels/omlx_counters.py)."""

from __future__ import annotations

import logging

from yunshu_engine.arch.qwen4.kernels.omlx_counters import OmlxCounters


def test_hc_counts_one_row_and_multirow_calls_apart():
    c = OmlxCounters()
    c.hc(1)
    c.hc(2)
    c.hc(6)
    c.moe_one_row()
    assert c.hc_multirow == 2 and c.hc_1row == 1 and c.moe_1row == 1


def test_window_moe_counts_calls_and_rows():
    c = OmlxCounters()
    c.window_moe(2)
    c.window_moe(8)
    assert c.moe_window == 2 and c.moe_window_rows == 10


def test_declines_keyed_by_kind_and_reason_truncated():
    c = OmlxCounters()
    c.decline("qwen4_omlx_hc", "rows=3 outside the v2 decode geometry")
    c.decline("qwen4_omlx_hc", "rows=3 outside the v2 decode geometry")
    c.decline("qwen4_omlx_moe_window", "x" * 200)
    assert c.declines["qwen4_omlx_hc: rows=3 outside the v2 decode geometry"] == 2
    assert all(len(k) <= 80 for k in c.declines)


def test_step_logs_every_n_steps_only_when_on(caplog):
    c = OmlxCounters(log_every=3)
    with caplog.at_level(logging.INFO):
        for _ in range(6):
            c.step(on=True)
        c.step(on=False)
    lines = [
        r for r in caplog.records if r.getMessage().startswith("qwen4_omlx_counters")
    ]
    assert len(lines) == 2


def test_request_end_flags_long_request_without_any_engagement(caplog):
    c = OmlxCounters()
    c.step(on=False)  # one 1-row step ran: the path was available
    with caplog.at_level(logging.INFO):
        c.request_end(on=False, mtp=False, tokens=500)
        assert not caplog.records
        c.request_end(on=True, mtp=False, tokens=64)  # warm-up: not judged
        assert not any("ENGAGEMENT FAIL" in r.getMessage() for r in caplog.records)
        c.request_end(on=True, mtp=False, tokens=500)
    assert any("ENGAGEMENT FAIL" in r.getMessage() for r in caplog.records)
    caplog.clear()
    c.hc(1)
    with caplog.at_level(logging.INFO):
        c.request_end(on=True, mtp=False, tokens=500)
    assert not any("ENGAGEMENT FAIL" in r.getMessage() for r in caplog.records)


def test_only_the_family_s_own_steps_are_judged(caplog, monkeypatch):
    """A long reply of another model (its decode set has no such path) never logs ENGAGEMENT FAIL."""
    from types import SimpleNamespace

    from yunshu_engine import engagement
    from yunshu_engine.arch.qwen4.kernels import omlx_counters

    monkeypatch.setattr(omlx_counters, "COUNTERS", OmlxCounters())
    other, own = SimpleNamespace(), SimpleNamespace(omlx_decode=True)
    with caplog.at_level(logging.INFO):
        engagement.step(1, other)
        engagement.request_end(mtp=False, tokens=500, batch=other)
        assert not caplog.records
        engagement.step(1, own)
        engagement.request_end(mtp=False, tokens=500, batch=own)
    assert any("ENGAGEMENT FAIL" in r.getMessage() for r in caplog.records)
