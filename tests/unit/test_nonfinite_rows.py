"""A non-finite target distribution ends its row before it reaches a cache or a client."""

from __future__ import annotations

import pytest

from tests.support.round_driver_generic_support import (
    TinyLM,
    cpu_and_clear_log,  # noqa: F401
    make,
    mx,
    prompt,
    reference,
    request,
)
from yunshu_engine.round_driver import driver as drv


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("at", [1, 3])
@pytest.mark.parametrize("sampler", ["greedy", "keyed", "xtc", "mirostat"])
def test_nonfinite_logits_end_only_their_row_and_the_next_request_works(
    monkeypatch, bad, at, sampler
):
    from yunshu_engine.batch_runner import RowParams

    params = (
        None
        if sampler == "greedy"
        else RowParams(
            temperature=0.8,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            seed=191,
            xtc_probability=0.5 if sampler == "xtc" else 0.0,
            xtc_threshold=0.1,
            mirostat=2 if sampler == "mirostat" else 0,
        )
    )
    lm = TinyLM()
    ids = prompt(10)
    want = reference(lm, ids, 7)
    driver = make(lm, chunk=64)
    original = driver._draw
    calls = 0

    def poisoned(items, hidden, target_logits=None, **kw):
        nonlocal calls
        calls += 1
        # The generic layer returns target logits as its hidden array. Poison one
        # row at the boundary to the shared draw, including its queued-ahead draw.
        if calls == at:
            hidden = mx.array(hidden)
            for it in items:
                if it.row.req.handle == "bad" and it.count:
                    hidden[it.at + it.count - 1, :] = bad
        return original(items, hidden, target_logits=target_logits, **kw)

    monkeypatch.setattr(driver, "_draw", poisoned)
    offered = []
    from yunshu_engine.kernels import buffer_cache

    monkeypatch.setattr(
        buffer_cache, "offer_restore_buffers", lambda cache: offered.append(cache)
    )
    driver.add(request(lm, ids, 7, handle="good"))
    driver.add(request(lm, ids, 12, handle="bad", sampling=params, logprobs=True))
    good, faults = [], []
    while driver.busy():
        for event in driver.step():
            if event.handle == "good":
                assert event.fault is None
                good.append(event.token)
            elif event.fault is not None:
                faults.append(event.fault)
    assert good == want
    assert len(faults) == 1 and "non-finite" in str(faults[0]).lower()
    assert len(offered) <= 1  # only the healthy row may seed the pool
    monkeypatch.setattr(driver, "_draw", original)
    driver.add(request(lm, ids, 7, handle="next"))
    got = []
    while driver.busy():
        for event in driver.step():
            assert event.fault is None
            got.append(event.token)
    assert got == want


def test_masked_logits_are_valid_and_the_check_is_lazy(monkeypatch):
    from yunshu_engine.round_driver.finite import checked_tokens

    def no_read(*args, **kwargs):
        raise AssertionError("the finite check must not synchronize")

    with monkeypatch.context() as patch:
        patch.setattr(mx, "eval", no_read)
        patch.setattr(mx, "async_eval", no_read)
        token = checked_tokens(mx.array([2]), mx.array([[-mx.inf, 0.0, 1.0]]))
    assert token.tolist() == [2]
    assert checked_tokens(mx.array([2]), mx.array([[-mx.inf] * 3])).tolist() == [-1]


@pytest.mark.parametrize("kind", ["adopted", "reference", "reply"])
def test_quarantined_cache_is_not_published_or_pooled(monkeypatch, kind):
    lm = TinyLM()
    driver = make(lm, chunk=64)
    driver.add(request(lm, prompt(4), n=4, handle="bad"))
    driver.step()
    row = driver.rows[0]
    row.finished = row.faulted = row.quarantined = True
    point = (3, [], [], [], "end")
    row.reference_point = point if kind == "reference" else None
    row.adopted_point = point if kind == "adopted" else None
    row.restore_point = point
    calls = []
    monkeypatch.setattr(
        driver, "_republish_reference", lambda *a: calls.append("reference")
    )
    driver.finish_hook = lambda r: calls.append("reply")
    from yunshu_engine.kernels import buffer_cache

    monkeypatch.setattr(
        buffer_cache, "offer_restore_buffers", lambda c: calls.append("pool")
    )
    driver.rows.clear()
    driver._release([row])
    assert calls == []
    assert (
        row.cache
        is row.reference_point
        is row.restore_point
        is row.adopted_point
        is None
    )


def test_nonfinite_tree_draws_mark_only_the_bad_nodes():
    from types import SimpleNamespace

    from yunshu_engine.arch.qwen35.tree_verify import TreeShape

    row = drv._Row(
        req=SimpleNamespace(guide=None, processors=[], logprobs=False),
        cache=None,
        mtp_cache=None,
    )
    logits = mx.array([[[0.0, 2.0], [float("nan"), 0.0], [1.0, float("inf")]]])
    targets, _ = drv.tree_targets(
        row, logits, TreeShape([-1, 0, 0]), mx.array([[1, 1, 1]])
    )
    assert targets.tolist() == [1, -1, -1]


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("tree", [False, True])
def test_model_can_ban_its_own_placeholder_ids(sampled, tree):
    from yunshu_engine.arch.qwen35.tree_verify import TreeShape
    from yunshu_engine.batch_runner import RowParams

    class BanningLM(TinyLM):
        def __call__(self, *args, **kwargs):
            out = super().__call__(*args, **kwargs)
            # mlx-vlm lfm3_audio bans placeholder IDs in the model itself.
            out.logits[..., :3] = -mx.inf
            return out

    lm = BanningLM()
    params = (
        RowParams(temperature=0.8, top_p=1.0, top_k=0, min_p=0.0, seed=191)
        if sampled
        else None
    )
    if tree:
        from types import SimpleNamespace

        from mlx_vlm.models.cache import KVCache

        from yunshu_engine.keyed_sampling import KeyedSampler

        logits = lm(
            mx.array([prompt(3)]),
            cache=[KVCache() for _ in lm.layers],
        ).logits
        row = drv._Row(
            req=SimpleNamespace(guide=None, processors=[], logprobs=True),
            cache=None,
            mtp_cache=None,
            keyed=KeyedSampler(params, 191) if sampled else None,
        )
        tokens, reports = drv.tree_targets(
            row, logits, TreeShape([-1, 0, 1]), mx.array([[4, 5, 6]])
        )
        assert all(t >= 3 for t in tokens.tolist())
        assert mx.all(mx.isfinite(reports[:, 3:])).item()
    else:
        driver = make(lm)
        driver.add(request(lm, prompt(8), 5, sampling=params, logprobs=True))
        events = []
        while driver.busy():
            events.extend(driver.step())
        assert len(events) == 5
        assert all(e.fault is None and e.token >= 3 for e in events)


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("window", [1, 3])
def test_plain_and_window_checks_reuse_the_normalization(monkeypatch, sampled, window):
    from yunshu_engine.batch_runner import RowParams
    from yunshu_engine.keyed_sampling import KeyedSampler, seed_base
    from yunshu_engine.round_driver.contracts import Item

    params = (
        RowParams(temperature=0.8, top_p=0.9, top_k=3, min_p=0.0, seed=191)
        if sampled
        else None
    )
    row = drv._Row(
        req=drv.Request([1, 2], 8, sampling=params, logprobs=sampled),
        cache=None,
        mtp_cache=None,
        keyed=KeyedSampler(params, 191) if sampled else None,
        base=seed_base(191) if sampled else None,
    )
    driver = object.__new__(drv.RoundDriver)
    logits = mx.array([[0.0, -mx.inf, 2.0, 1.0]] * window)
    calls = []
    real = mx.logsumexp

    def counted(x, *args, **kw):
        calls.append(x.shape)
        return real(x, *args, **kw)

    monkeypatch.setattr(mx, "logsumexp", counted)
    driver._draw([Item("d", row, at=0, count=window)], None, target_logits=logits)
    checked = list(calls)
    calls.clear()
    monkeypatch.setattr(drv, "checked_tokens", lambda tokens, logits, **kw: tokens)
    driver._draw([Item("d", row, at=0, count=window)], None, target_logits=logits)
    assert calls == checked
