"""A row whose join fails half way leaves nothing for the next request. The packed Qwen3.5 set takes a row in layer by layer; an
error in between left the recurrent states of the layers already moved in front of the next row's: that request was answered
from another one's state, without an error. Needs the tile kernels, so it runs on Metal.

Without ``RoundDriver._clean_set`` only the cases of our own error turn red: after a device error the recovery empties the
set itself (``Recovery._clear``)."""
# ruff: noqa: F811  (imported fixtures are used as test arguments)

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.driver_layers import layer_for  # noqa: E402
from tests.support.round_driver_support import (  # noqa: E402,F401
    PROMPTS,
    one_atom_prefill_segments,
    restore_probe_lane_mode,
    tiny,
)
from yunshu_engine.batch_runner import BatchRunner  # noqa: E402
from yunshu_engine.round_driver.driver import RoundDriver  # noqa: E402

ERRORS = {
    "own": ValueError("a bug"),
    "device": RuntimeError("[METAL] Command buffer execution failed: a timeout"),
}


def _runner(lm, head):
    runner = BatchRunner(lm, None)
    runner.driver = RoundDriver(
        lm, layer=layer_for(lm), drafter=head, stop_tokens=set(), chunk=128
    )
    runner._schedule = lambda: None
    runner._apc_admit = lambda ids: False
    return runner


def _ask(runner, ids):
    job = runner._new_job(ids, max_tokens=12)
    runner._pending.append(job)
    for _ in range(400):
        if job.terminal:
            break
        runner._drive_slice_body(False)
    items = [job.out.get_nowait() for _ in range(job.out.qsize())]
    return [i[0] for i in items if isinstance(i, tuple)], items[-1]


@pytest.mark.parametrize("error", sorted(ERRORS))
@pytest.mark.parametrize("where", ["set", "head"])
@pytest.mark.parametrize("drafts", [False, True], ids=["plain", "mtp"])
def test_the_next_request_reads_its_own_state(tiny, monkeypatch, drafts, where, error):
    if where == "head" and not drafts:
        pytest.skip("no head")
    lm, head = tiny
    first, want = [
        _ask(_runner(lm, head if drafts else None), PROMPTS[k])[0] for k in (1, 2)
    ]
    assert len(first) == len(want) == 12
    runner = _runner(lm, head if drafts else None)
    driver, failed = runner.driver, []
    part = driver.batch if where == "set" else driver.head
    if where == "set":
        real = part._store_layer

        def broken(*a):
            if not failed:
                failed.append(1)
                raise ERRORS[error]
            return real(*a)

        monkeypatch.setattr(part, "_store_layer", broken)
    else:
        write = type(part.slots).write_prefix

        def broken(slots, *a):
            if slots is part.slots and not failed:
                failed.append(1)
                raise ERRORS[error]
            return write(slots, *a)

        monkeypatch.setattr(type(part.slots), "write_prefix", broken)
    out, end = _ask(runner, PROMPTS[1])
    assert failed
    if (
        error == "device"
    ):  # the recovery brings that request back (round_driver/recovery.py)
        assert out == first
    else:
        assert end is ERRORS[error]
    left = [len(rows) for rows in driver.batch.state if rows]
    got, _ = _ask(runner, PROMPTS[2])
    assert got == want
    assert not left
    if drafts:
        assert not driver.head.rows
