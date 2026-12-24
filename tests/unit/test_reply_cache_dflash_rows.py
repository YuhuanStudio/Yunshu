"""B-538 on DFlash rows (tiny packed target and drafter): two rows that finish while a third decodes hand the store
their own caches, the same as alone."""
# ruff: noqa: F811

from tests.support.driver_layers import layer_for
from tests.support.round_driver_apc_support import _manager
from tests.support.round_driver_dflash_support import (  # noqa: F401
    _draft,
    _no_credit,
    mx,
    restore_probe_lane_mode,
    target,
)


def _stored(target, jobs):
    """Run ``jobs`` [(prompt, max_tokens)] together; per handle the cache the reply store was offered."""
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    driver = RoundDriver(
        target,
        layer=layer_for(target),
        dflash_drafter=_draft(target),
        chunk=16,
        apc=_manager(),
        stop_tokens=set(),
    )
    driver._credit_prefill = _no_credit
    got: dict = {}

    def hook(row):
        got[row.req.handle] = (
            row.n,
            [
                mx.array(c.keys[..., : c.offset, :])
                for c in row.cache
                if hasattr(c, "trim")
            ],
        )
        return True

    driver.finish_hook = hook
    for handle, (prompt, tokens) in jobs.items():
        driver.add(Request(prompt, tokens, handle=handle))
    for _ in range(300):
        if not driver.busy():
            return got
        driver.step()
    raise AssertionError("the driver did not finish")


def test_two_dflash_rows_ending_beside_a_third_hand_over_their_own_caches(target):
    jobs = {
        "a": (list(range(4, 40)), 10),
        "b": (list(range(9, 60)), 10),
        "c": (list(range(6, 30)), 60),
    }
    together = _stored(target, jobs)
    assert set(together) == set(jobs)
    for handle in ("a", "b"):
        n, keys = together[handle]
        alone_n, alone = _stored(target, {handle: jobs[handle]})[handle]
        assert n in (alone_n, alone_n + 1)  # beside a row the queued token is committed
        k = min(n, alone_n)
        assert keys and all(
            mx.array_equal(x[..., :k, :], y[..., :k, :]).item()
            for x, y in zip(keys, alone, strict=True)
        )
