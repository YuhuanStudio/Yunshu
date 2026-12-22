"""A declined Qwen4 fused GDN verify is counted every time, not only logged three times."""

from __future__ import annotations

import inspect

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.kernels.omlx_q4 import gdn_prework


def test_the_count_is_outside_the_three_line_log_limit():
    src = inspect.getsource(gdn_prework)
    record = src.index('fallbacks.record("qwen4_gdn_verify_gate"')
    assert record < src.index("_VERIFY_REJECT_DIAG += 1")


def test_plain_chat_and_prefill_are_not_declined_verifies():
    from types import SimpleNamespace

    check = gdn_prework._count_qwen4_verify_decline
    assert not check(True, SimpleNamespace(is_speculating=False), 1, 1)
    assert not check(True, SimpleNamespace(is_speculating=False), 128, 1)
    assert not check(False, SimpleNamespace(is_speculating=True), 2, 2)
    assert check(True, SimpleNamespace(is_speculating=True), 1, 1)
