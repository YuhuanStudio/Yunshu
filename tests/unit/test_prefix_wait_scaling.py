"""``BatchRunner._prefix_wait`` measured the common prefix of waiter and producer once per pair instead of slicing both
prompts at every eligible point on every slice: tokens copied per later call are zero at n, 4n and 16n, and the decisions
equal the old slice comparison."""

import random
from types import SimpleNamespace

from yunshu_engine import token_prefix
from yunshu_engine.batch_runner import BatchRunner, RunStats, _Job


class Ids(list):
    copied = 0

    def __getitem__(self, k):
        out = super().__getitem__(k)
        if isinstance(k, slice):
            type(self).copied += len(out)
        return out


def job(ids, *, salt=7):
    return _Job(
        ids=ids, max_tokens=8, greedy=True, sampling=None, use_draft=False,
        logprobs=False, top_logprobs=0, processors=[], prompt_kwargs={}, salt=salt,
        seed=None, cancel_event=None, stats=RunStats(),
    )  # fmt: skip


def runner():
    return BatchRunner(object(), object(), apc_manager=SimpleNamespace())


def test_later_calls_copy_no_tokens_at_any_size():
    per_call = []
    for n in (4096, 4 * 4096, 16 * 4096):
        r = runner()
        a = job(Ids(range(n + 100)))
        b = job(Ids(list(range(n)) + [999999]))
        r._prefix_producers = [(a, list(range(1024, n, 1024)))]
        assert r._prefix_wait(b)  # first call measures the pair
        Ids.copied = 0
        for _ in range(20):
            assert r._prefix_wait(b)
        per_call.append(Ids.copied)
    assert per_call == [0, 0, 0]


def test_common_prefix_len_matches_the_slice_rule():
    rng = random.Random(3)
    for _ in range(300):
        n = rng.randrange(0, 3000)
        a = [rng.randrange(3) for _ in range(n)]
        b = list(a[: rng.randrange(0, n + 1)]) + [
            rng.randrange(3) for _ in range(rng.randrange(0, 50))
        ]
        c = token_prefix.common_prefix_len(a, b)
        for m in {0, c, c + 1, min(len(a), len(b)), rng.randrange(0, n + 1)}:
            if m <= min(len(a), len(b)):
                assert (a[:m] == b[:m]) == (m <= c)


def test_decisions_equal_the_old_slice_comparison():
    rng = random.Random(5)
    for _ in range(100):
        base = [rng.randrange(50) for _ in range(rng.randrange(2000, 6000))]
        cut = rng.randrange(0, len(base))
        a = job(list(base))
        b = job(base[:cut] + [-1] + base[cut + 1 :])
        pts = sorted(rng.sample(range(1, len(base)), 5))
        r = runner()
        r.PREFIX_WAIT_COST = 10**9  # the prefix decision alone, without the cost rule
        r._prefix_producers = [(a, pts)]
        old = any(n < len(b.ids) and b.ids[:n] == a.ids[:n] for n in pts)
        assert r._prefix_wait(b) == old
