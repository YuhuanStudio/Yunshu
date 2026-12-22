"""SPEC-66 Stage A: the APC miss-position diagnosis log.

Production 12-19 22:00-22:40: one long agent conversation stored its tip every turn
(``APC store: 280128 ... ok=True``) with 0 hits while ``cached_tokens`` stayed pinned at
121104 — the hit length alone cannot say WHERE consecutive prompts diverge. ``_diagnose_prefix_miss``
logs the raw first-mismatch index (vLLM reports ``num_cached_tokens``, SGLang its radix match
length; neither reports the position), the ids around it, and the store/lookup key inputs, and it
tests the other hypothesis: a token-prefix stored under a different namespace. Silent in healthy
operation, never raises, one line per prompt.
"""

from __future__ import annotations

import collections
import logging
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _mgr  # noqa: E402
from yunshu_engine.apc_manager import _first_mismatch, _ids_window  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


@pytest.fixture(autouse=True)
def info_logs(caplog):
    caplog.set_level(logging.INFO, logger="yunshu_engine.apc_manager")
    return caplog


def _diag_lines(caplog):
    return [
        r.getMessage() for r in caplog.records if "APC miss diagnosis" in r.getMessage()
    ]


# --- helpers ----------------------------------------------------------------------------


def test_first_mismatch_finds_the_raw_position():
    a = np.asarray(list(range(100)) + [7] * 50)
    b = np.asarray(list(range(100)) + [8] * 50)
    assert _first_mismatch(a, b) == 100
    # a pure prefix (or equality) reports min length, not a mismatch
    assert _first_mismatch(a, np.asarray(list(range(60)))) == 60
    assert _first_mismatch(a, a) == 150


def test_ids_window_brackets_the_position():
    w = _ids_window(np.arange(1000), 500)
    assert w[0] == 484 and w[-1] == 515 and len(w) == 32
    assert _ids_window(np.arange(10), 2) == list(range(10))  # clamped at the start


# --- the diagnosis itself -----------------------------------------------------------------


def test_a_longer_same_namespace_tip_that_diverges_is_reported_with_its_position(
    info_logs,
):
    manager = _mgr()
    n = 5000
    diverge = 1500
    prompt = list(range(diverge)) + [99_000 + i for i in range(n - diverge)]
    # the stored tip: the previous turn's prompt — differs at `diverge`
    tip = list(range(diverge)) + [55_000 + i for i in range(n - diverge)]
    manager._exact_cache[1000] = SimpleNamespace(
        token_ids=tuple(tip), extra_hash=0, prompt_cache=[]
    )
    manager._diagnose_prefix_miss(prompt, 0, hit_len=1024)
    lines = _diag_lines(info_logs)
    assert len(lines) == 1
    line = lines[0]
    assert f"prompt={n}" in line and "hit=1024" in line
    assert f"tip={n}" in line and "tip_mismatch=1500" in line
    assert "tip_tier=ram" in line
    # the ids around the mismatch travel on the line (decoded against the template later)
    assert "cur_ids[1484:1516]=[1484, 1485" in line
    assert "99000" in line and "55000" in line  # both sides of the window


def test_a_healthy_extension_stays_silent(info_logs):
    manager = _mgr()
    n = 5000
    prompt = list(range(n))
    # the tip IS the hit: nothing longer is stored, and the recent prompt is a pure prefix
    manager._exact_cache[1000] = SimpleNamespace(
        token_ids=tuple(range(4000)), extra_hash=0, prompt_cache=[]
    )
    manager.__dict__["_recent_prompts"] = collections.deque(
        [np.asarray(prompt[:4000], dtype=np.int64)]
    )
    manager._diagnose_prefix_miss(prompt, 0, hit_len=4000)
    assert _diag_lines(info_logs) == []


def test_a_diverged_recent_prompt_is_reported_even_without_a_longer_tip(info_logs):
    manager = _mgr()
    n = 5000
    prompt = list(range(2000)) + [99_000 + i for i in range(n - 2000)]
    # the previous turn rendered differently below position 2000 (no stored tip to compare)
    previous = list(range(2000)) + [77_000 + i for i in range(n - 2000)]
    manager.__dict__["_recent_prompts"] = collections.deque(
        [np.asarray(previous, dtype=np.int64)]
    )
    manager._diagnose_prefix_miss(prompt, 0, hit_len=1024)
    lines = _diag_lines(info_logs)
    assert len(lines) == 1
    assert "prev=5000" in lines[0] and "prev_mismatch=2000" in lines[0]
    assert "cur_ids[1984:2016]" in lines[0]
    assert "99000" in lines[0] and "77000" in lines[0]


def test_another_conversations_longer_tip_stays_silent(info_logs):
    # the repro's finding: text-only conversations share one namespace, so another
    # conversation's LONGER tip must not be diagnosed against this prompt — a candidate
    # sharing less than the hit is a different conversation (only the head is shared)
    manager = _mgr()
    n = 5000
    prompt = list(range(n))
    other_tip = list(range(200)) + [55_000 + i for i in range(n - 200)]
    manager._exact_cache[1000] = SimpleNamespace(
        token_ids=tuple(other_tip), extra_hash=0, prompt_cache=[]
    )
    manager._diagnose_prefix_miss(prompt, 0, hit_len=1024)
    assert _diag_lines(info_logs) == []


def test_the_key_mismatch_branch_names_both_namespaces(info_logs):
    manager = _mgr()
    n = 5000
    prompt = list(range(n))
    # the same tokens stored under a DIFFERENT namespace, longer than the hit
    manager._exact_cache[1000] = SimpleNamespace(
        token_ids=tuple(range(4500)), extra_hash=999, prompt_cache=[]
    )
    manager._diagnose_prefix_miss(prompt, 0, hit_len=100)
    lines = _diag_lines(info_logs)
    assert len(lines) == 1
    assert "stray=len4500" in lines[0]
    assert "ns=999,tier=ram,lookup_ns=0" in lines[0]


def test_one_line_per_prompt_when_the_probe_loop_re_asks(info_logs):
    manager = _mgr()
    n = 5000
    prompt = list(range(1500)) + [99_000 + i for i in range(n - 1500)]
    tip = list(range(1500)) + [55_000 + i for i in range(n - 1500)]
    manager._exact_cache[1000] = SimpleNamespace(
        token_ids=tuple(tip), extra_hash=0, prompt_cache=[]
    )
    for _ in range(3):  # the coordinator's descending-maximum probe loop
        manager._diagnose_prefix_miss(prompt, 0, hit_len=1024)
    assert len(_diag_lines(info_logs)) == 1


def test_a_cold_cache_says_nothing(info_logs):
    manager = _mgr()
    manager._diagnose_prefix_miss(list(range(5000)), 0, hit_len=0)
    assert _diag_lines(info_logs) == []


def test_short_prompts_are_never_diagnosed(info_logs):
    manager = _mgr()
    manager._exact_cache[1000] = SimpleNamespace(
        token_ids=tuple(range(100)), extra_hash=0, prompt_cache=[]
    )
    manager._diagnose_prefix_miss(list(range(200)), 0, hit_len=0)
    assert _diag_lines(info_logs) == []


def test_a_short_prompt_is_explained_at_debug_against_its_own_turn(caplog):
    caplog.set_level(logging.DEBUG, logger="yunshu_engine.apc_manager")
    manager = _mgr()
    manager._exact_cache[1000] = SimpleNamespace(
        token_ids=(*range(90), 7, 7), extra_hash=0, prompt_cache=[]
    )
    manager._diagnose_prefix_miss([*range(90), 8, 8, 8], 0, hit_len=0)
    assert "tip_mismatch=90" in _diag_lines(caplog)[0]
    caplog.clear()
    # another conversation's entry shares a head only: nothing to say
    manager._diagnose_prefix_miss([*range(20), *range(500, 600)], 0, hit_len=0)
    assert _diag_lines(caplog) == []


def test_the_diagnosis_never_raises_on_a_hostile_cache(info_logs):
    manager = _mgr()

    class Boom:
        token_ids = None  # len() raises
        extra_hash = 0

    manager._exact_cache[7] = Boom()
    manager._diagnose_prefix_miss(list(range(5000)), 0, hit_len=0)
    # the failure is swallowed (debug only); the request's lookup is unaffected
    assert _diag_lines(info_logs) == []


# --- the hook wiring -----------------------------------------------------------------------


def test_the_wrapper_diagnoses_a_partial_hit_and_not_a_full_one(monkeypatch):
    manager = _mgr()
    calls = []
    monkeypatch.setattr(manager, "_lookup_exact_cache", lambda *a, **k: (None, 5))
    monkeypatch.setattr(manager, "_diagnose_prefix_miss", lambda *a: calls.append(a))
    manager.lookup_exact_cache(list(range(100)), extra_hash=7)
    assert calls == [(list(range(100)), 7, 5)]
    calls.clear()
    monkeypatch.setattr(manager, "_lookup_exact_cache", lambda *a, **k: (None, 100))
    manager.lookup_exact_cache(list(range(100)), extra_hash=7)
    assert calls == []  # a full hit has nothing to diagnose
