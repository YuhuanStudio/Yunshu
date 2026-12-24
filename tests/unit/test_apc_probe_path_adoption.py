"""SPEC-67 B2 wiring (lead 04:4x): the checkpoint-plan probe path takes the adoption.

The target traffic — agent turns that store a checkpoint every turn — runs the coordinator's
checkpoint-plan PROBE path: a non-canonical lookup that never sets _CANONICAL_LOOKUP. The
adoption interception was canonical-only, so the zero-copy resume never ran on real
conversations (replay-b5: 43 padded publishes, RAM-served turns, 0 adoptions — an optimization
the target traffic never takes is half-wired, and that is not allowed).

The wiring: the candidate boundary from probe_exact_length reaches the adoption (``adopt_at``),
and an adopted (retired) entry must NEVER be lost to retract_lookup — the driver's acceptance
can refuse an adopted hit after the lookup returned (layer layout or range), and the probe loop
itself retracts refused restores. The hit's undo record carries the retired entry; the
retraction puts it back exactly as it was (the row never touched it — the refusal precedes any
handoff — and the cells' offset was already its own length).

The store side: the entries are published through the REAL path — defer_reference_checkpoint +
flush_deferred_checkpoints, which stores them as an OWNED snapshot (the clone wrapper returns
the list as-is: nothing is copied, the Option A pad's capacity survives to the entry the
adoption guard reads — b3's capacity variances are the row-end buffer's own block padding, not
a store-time strip).
"""

from __future__ import annotations

import logging

import mlx.core as mx
import pytest

from tests.support.apc_manager_support import _coordinator, _mgr  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    """Per-test CPU device (the apc-test convention) — NEVER at module level."""
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


from mlx_vlm.models.cache import KVCache  # noqa: E402

from yunshu_engine import engagement  # noqa: E402
from yunshu_engine.apc_manager import _sequence_hash  # noqa: E402

N = 300


def _ids(turn):
    return [turn * 1000 + i for i in range(N)]


def _capacity_cell(length, cap):
    """A real KVCache whose capacity (keys.shape[2]) is what the adoption guard reads —
    the Option A publish shape: the buffer padded to logical + headroom."""
    cell = KVCache()
    cell.keys = mx.zeros((1, 1, cap, 4))
    cell.values = mx.zeros((1, 1, cap, 4)) * 2
    cell.offset = length
    return cell


def _conversation(manager):
    """The divergence-point harness shape: turn 1 stores a 256-token checkpoint; turn 2
    extends it. Returns (coordinator, first, second, key)."""
    c = _coordinator(manager)
    first = _ids(1)
    policy = {
        "points": [(128, 300), (256, 300)],
        "writes": [(128, 300), (256, 300)],
        "lookup_points": [128, 256],
        "tail": 256,
        "written": 0,
    }
    c.set_request(first, policy)
    c.checkpoint_lengths(first, set())
    second = first + list(range(500, 700))
    policy2 = {
        "points": [(128, 300), (448, 300)],
        "writes": [(128, 300), (448, 300)],
        "lookup_points": [128, 448],
        "tail": 448,
        "written": 0,
    }
    c.set_request(second, policy2)
    key = _sequence_hash(tuple(first[:256]), 0, manager.block_size)
    return c, first, second, key


def _publish(c, tokens, cell):
    """The real reference-publish path: defer + flush store it as an OWNED snapshot."""
    assert c.defer_reference_checkpoint(tokens, [cell], extra_hash=0)
    c.flush_deferred_checkpoints()


def _lookup(c, second):
    return c.lookup(
        second,
        extra_hash=0,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )


def test_the_probe_path_adopts_the_candidate_boundary_in_place(caplog):
    """The candidate boundary (256 — turn 1's prompt-end checkpoint, reachable as the tail
    key) is adopted in place on the probe path: the zero-copy resume runs on the target
    traffic's own lookup shape."""
    caplog.set_level(logging.INFO, logger="yunshu_engine.apc_manager")
    manager = _mgr(prefill_alignment=64)
    c, first, second, key = _conversation(manager)
    cap = len(second) + 500
    _publish(c, first[:256], _capacity_cell(256, cap))
    assert key in manager._exact_cache
    # the owned publish stores the padded buffer as it is — the headroom survives the store
    assert int(manager._exact_cache[key].prompt_cache[0].keys.shape[2]) == cap
    before = engagement._counts.get("apc_lookup_adopted", 0)
    got = _lookup(c, second)
    assert got is not None and got["prefix_len"] == 256
    assert "adopted the resident 256-token checkpoint in place" in caplog.text
    assert engagement._counts.get("apc_lookup_adopted", 0) == before + 1
    # the entry retired: its buffers moved to the row — ONE copy for the conversation
    assert key not in manager._exact_cache
    assert (
        "_adopt_retired" not in manager.__dict__
    )  # the hand-over ended with the lookup


def test_a_refused_adoption_puts_the_entry_back():
    """The lead's exact case (04:4x): a refusal, then the retract, then the adopted entry
    STAYS — the driver's acceptance refuses the hit after the lookup returned (layer layout
    or range), and retract_lookup must not lose the retired entry."""
    manager = _mgr(prefill_alignment=64)
    c, first, second, key = _conversation(manager)
    _publish(c, first[:256], _capacity_cell(256, len(second) + 500))
    got = _lookup(c, second)
    assert got is not None and got["prefix_len"] == 256
    assert key not in manager._exact_cache  # adopted: retired
    tokens_after = manager.stats.matched_tokens
    manager.retract_lookup(got["prefix_len"])
    # the entry is back, exactly as it was
    assert key in manager._exact_cache
    entry = manager._exact_cache[key]
    assert entry.token_ids == tuple(first[:256])
    assert manager.stats.matched_tokens == tokens_after - 256
    # and the conversation can still hit it afterwards
    got2 = _lookup(c, second)
    assert got2 is not None and got2["prefix_len"] == 256


def test_a_restart_takes_the_numbers_back_and_leaves_the_entry_with_its_row():
    """A row that starts again after a failed step was counted before. The row uses the adopted buffers: the entry must not
    come back beside it, and the hit stays the one its checkpoint plan reads."""
    manager = _mgr(prefill_alignment=64)
    c, first, second, key = _conversation(manager)
    _publish(c, first[:256], _capacity_cell(256, len(second) + 500))
    before = manager.stats.matched_tokens
    got = _lookup(c, second)
    assert got is not None and key not in manager._exact_cache
    hit = manager._last_hit
    manager.retract_lookup(got["prefix_len"], served=True)
    assert manager.stats.matched_tokens == before
    assert key not in manager._exact_cache and manager._last_hit is hit


def test_a_capacity_short_entry_falls_through_to_the_clone():
    """No capacity for the prompt: the adoption declines and the unchanged clone path serves
    the same boundary — the entry is NOT retired."""
    manager = _mgr(prefill_alignment=64)
    c, first, second, key = _conversation(manager)
    _publish(c, first[:256], _capacity_cell(256, 256))
    got = _lookup(c, second)
    assert got is not None and got["prefix_len"] == 256  # served — by the clone
    assert key in manager._exact_cache  # NOT retired
