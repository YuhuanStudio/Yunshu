"""C36: one long prompt must not evict a shorter, unrelated prompt's tips while both fit the RAM budget.

Regression guard, not a failing-first test: on main (tips only) and with fork points this case passes (the lead re-ran it 12-04 on main).
Served 27B / Flash-Next (12-04): a 120K prompt stored after a 60K one left the 60K resend with 0 restored tokens although both fit the
byte budget. The test scales the budget down (rows of ``kv`` are 256 B per token) and stores the same chain shapes.
"""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _coordinator  # noqa: E402
from tests.unit.test_apc_fork_points import kv, lookup  # noqa: E402

N_A = 58674
N_C = 2 * N_A
WIDTH = 32


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _manager(budget_bytes: int):
    import yunshu_engine.apc_manager as am
    from tests.support.apc_manager_support import IM_START, USER

    return am.YunshuAPCManager(
        num_blocks=8,
        block_size=16,
        overrides={"memory_max_gb": budget_bytes / (1 << 30)},
        head_marker=(IM_START, USER),
        prefill_stride=2048,
        prefill_alignment=64,
    )


def _store_chain(manager, ids):
    c = _coordinator(manager)
    c.checkpoint_lengths(ids, set())
    stored = sorted(c._store_lengths)
    for n in stored:
        assert not c.store_declines(n), n
        manager.store_exact_cache(ids[:n], kv(n, WIDTH), extra_hash=7)
    return stored


@pytest.mark.parametrize("forks", [True, False], ids=["with-fork-points", "tips-only"])
def test_a_long_prompt_does_not_evict_a_shorter_prompts_tips_while_both_fit(
    monkeypatch, forks
):
    per_token = 2 * WIDTH * 4  # keys + values, float32
    # the production ratio: both prompts' tips (4 + 8 GiB of K/V, stored as two checkpoints each) in a 32 GiB budget is about 2.7x their rows
    budget = int(2.5 * (N_A + N_C) * per_token)
    manager = _manager(budget)
    if not forks:
        monkeypatch.setattr(manager, "fork_points", lambda final: [])
    ids_a = list(range(N_A))
    stored_a = _store_chain(manager, ids_a)
    tip_a = stored_a[-1]
    manager.begin_request()
    ids_c = [3_000_000 + k for k in range(N_C)]
    stored_c = _store_chain(manager, ids_c)
    manager.begin_request()
    assert manager._resident_bytes_locked() <= manager.memory_max_bytes
    hit = lookup(_coordinator(manager), ids_a)
    restored = 0 if hit is None else hit["prefix_len"]
    assert restored == tip_a, (
        f"resend of A restored {restored} of its tip {tip_a} after C: stored A {stored_a} C {stored_c}; "
        f"held {sorted(len(e.token_ids) for e in manager._exact_cache.values())}"
    )
