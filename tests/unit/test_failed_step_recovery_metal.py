"""``test_failed_step_recovery.py`` on the packed Qwen3.5 layer, whose verify kernels need an M5-class GPU: shared slots with
recurrent state, the MTP head's slots and the DFlash2 batch, and rows that start again from a prefix-cache checkpoint."""
# ruff: noqa: F811  (imported fixtures are used as test arguments)

import pytest

from tests.support.driver_layers import layer_for
from tests.support.failed_step_support import OOM, TIMEOUT, run_broken, sweep
from tests.support.round_driver_dflash_support import _draft
from tests.support.round_driver_support import (  # noqa: F401
    PROMPTS,
    one_atom_prefill_segments,
    restore_probe_lane_mode,
    tiny,
)

pytestmark = pytest.mark.m5_gpu
KINDS = ["plain", "mtp", "dflash", "dflash_off"]


def _manager():
    from yunshu_engine.apc_manager import YunshuAPCManager

    m = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={
            "memory_max_gb": 1,
            "checkpoint_entries": 8,
            "checkpoint_interval_tokens": 256,
        },
    )
    m._memory_headroom = lambda: 64 << 30  # not the host's business here
    return m


@pytest.fixture
def build(tiny):
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm, head = tiny
    draft = _draft(lm)

    def new(kind, apc=None):
        return RoundDriver(
            lm,
            layer=layer_for(lm),
            drafter=head if kind == "mtp" else None,
            dflash_drafter=draft if kind == "dflash" else None,
            plain_verify=kind == "dflash_off",
            stop_tokens=set(),
            chunk=128,
            apc=apc,
        )

    def requests():
        return [Request(p, 20 + 3 * i, handle=i) for i, p in enumerate(PROMPTS)]

    return new, requests


@pytest.mark.parametrize(
    "text,stride", [(TIMEOUT, 5), (OOM, 7)], ids=["timeout", "oom"]
)
@pytest.mark.parametrize("kind", KINDS)
def test_a_failure_at_any_point_changes_no_token(
    build, monkeypatch, kind, text, stride
):
    new, requests = build
    probe = sweep(
        lambda: new(kind),
        requests,
        monkeypatch,
        text,
        stride,
        sizes=[20, 23, 26],
        join_after={2: 5},
    )
    assert len(probe.names) > 40
    assert (probe.driver.drafted > 0) == (kind in ("mtp", "dflash"))


@pytest.mark.parametrize("kind", ["plain", "mtp"])
def test_a_row_starts_again_from_its_stored_checkpoint(build, monkeypatch, kind):
    """The prefix cache holds the prompt: the row prefills its end only, and answers the same."""
    new, requests = build
    want, _ = run_broken(
        lambda: new(kind, _manager()), requests(), monkeypatch, lambda n, d: None
    )
    driver = new(kind, _manager())
    restarted = []

    def fire(n, d):
        # the row with the long prompt
        if not restarted and any(
            r.generated == 9 and len(r.req.ids) > 256 for r in d.batch.rows
        ):
            restarted.append(1)
            return TIMEOUT
        return None

    real = type(driver.recovery)._restart

    def restart(self, row):
        real(self, row)
        restarted.append(row.hit)

    monkeypatch.setattr(type(driver.recovery), "_restart", restart)
    got, breaker = run_broken(lambda: driver, requests(), monkeypatch, fire)
    assert breaker.fired == 1 and got == want
    assert max(restarted[1:]) >= 256


@pytest.mark.parametrize("kind", KINDS)
def test_memory_for_one_row_only_answers_all_of_them(build, monkeypatch, kind):
    new, requests = build
    want, _ = run_broken(lambda: new(kind), requests(), monkeypatch, lambda n, d: None)
    got, breaker = run_broken(
        lambda: new(kind),
        requests(),
        monkeypatch,
        lambda n, d: OOM if len(d.batch.rows) > 1 else None,
    )
    assert breaker.fired and got == want


@pytest.mark.parametrize("kind", KINDS)
def test_a_real_refused_allocation_changes_no_token(build, monkeypatch, kind):
    """MLX's own error, raised by an evaluation that also holds the step's forward."""
    import mlx.core as mx

    new, requests = build
    want, _ = run_broken(lambda: new(kind), requests(), monkeypatch, lambda n, d: None)
    driver, hit = new(kind), []
    side = 1 << 21

    def refused(real):
        def call(*arrays, **kw):
            if len(hit) < 2 and len(driver.batch.rows) > 1:
                hit.append(1)
                row = mx.zeros((side,), dtype=mx.uint8)
                arrays = (*arrays, row[:, None] + row[None])  # 4 TiB
            return real(*arrays, **kw)

        return call

    for name in ("eval", "async_eval"):
        monkeypatch.setattr(mx, name, refused(getattr(mx, name)))
    got, _ = run_broken(lambda: driver, requests(), monkeypatch, lambda n, d: None)
    assert len(hit) == 2 and got == want


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_join_that_fails_half_way_leaves_nothing(build, monkeypatch, kind, beside):
    """A row moves into the shared slots layer by layer: one that fails in between is in no list yet, and what it left there
    stood in front of the next row's state."""
    from tests.support.failed_step_support import Breaker, drive

    new, requests = build
    rows = lambda: requests()[: 2 if beside else 1] if beside else [requests()[1]]  # noqa: E731
    want, _ = run_broken(lambda: new(kind), rows(), monkeypatch, lambda n, d: None)
    at = 0
    while True:
        driver, joining, asked = new(kind), [], []
        for part in (driver.batch, driver.head):
            if part is None:
                continue

            def join(moved, real=part.join):
                joining.append(1)
                try:
                    return real(moved)
                finally:
                    joining.clear()

            monkeypatch.setattr(part, "join", join)

        def fire(n, d, at=at, joining=joining, asked=asked):
            if not joining:
                return None
            asked.append(1)
            return TIMEOUT if len(asked) == at + 1 else None

        with Breaker(driver, fire).installed(monkeypatch) as breaker:
            got = drive(driver, rows())
        assert got == want, at
        if not breaker.fired:
            break
        at += 1
    assert at >= (
        0 if kind == "dflash" else 1
    )  # one shared-slot layer in the tiny model


def _state(driver):
    """``{(handle, positions): bits of the row's own part of the decode set}`` of every row."""
    import mlx.core as mx

    out = {}
    for r in driver.batch.rows:
        parts = []
        for a in driver.batch.arrays():
            if a.shape[0] <= r.slot:
                continue  # a table that is empty so far
            part = a[r.slot] if a.ndim != 4 else a[r.slot, :, : r.n]
            part = part.astype(mx.float32)
            parts.append((mx.sum(part).item(), mx.sum(mx.abs(part)).item()))
        out[r.req.handle, r.n] = parts
    return out


@pytest.mark.parametrize("kind", KINDS)
def test_a_refused_copy_beside_the_rows_takes_nothing_from_them(
    build, monkeypatch, kind
):
    """A copy for the cache is refused in an evaluation that also holds what the rows have queued: the step goes on without
    it (``Recovery.saw``), and no row starts again."""
    import mlx.core as mx

    new, requests = build
    want, _ = run_broken(lambda: new(kind), requests(), monkeypatch, lambda n, d: None)
    driver, refused, restarted, states = new(kind), [], [], {}
    driver.recovery._restart = restarted.append
    side, step = 1 << 21, driver._step_impl

    class Apc:
        def flush_deferred_checkpoints(self):
            nonlocal states
            row = mx.zeros((side,), dtype=mx.uint8)
            ahead = [r.ahead for r in driver.rows if r.ahead is not None]
            live = [a + 0 for a in driver.live_kv_arrays()]
            try:
                mx.eval(*ahead, *live, row[:, None] + row[None])  # 4 TiB
            except Exception as exc:
                refused.append(exc)
                raise
            finally:
                states |= _state(driver)

    def with_copy():
        if len(driver.batch.rows) > 1:
            driver._flush_pending([Apc()])
        return step()

    driver._step_impl = with_copy
    got, _ = run_broken(lambda: driver, requests(), monkeypatch, lambda n, d: None)
    assert len(refused) > 5 and got == want
    assert not restarted and driver.recovery.late is None
    if kind in ("plain", "dflash_off"):  # how deep a row drafts follows the clock
        control, clean = new(kind), {}
        plain = control._step_impl

        def seen():
            nonlocal clean
            if len(control.batch.rows) > 1:
                clean |= _state(control)
            return plain()

        control._step_impl = seen
        run_broken(lambda: control, requests(), monkeypatch, lambda n, d: None)
        # which step a prompt is read beside follows the clock, so the rows are compared position by position
        same = states.keys() & clean.keys()
        assert len(same) > 20 and all(states[k] == clean[k] for k in same)
