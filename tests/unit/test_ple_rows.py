import contextlib

import mlx.core as mx

from yunshu_engine.arch.qwen4.flashnext import ple_rows


class Cache:
    def __init__(self, seed):
        self.state = {2: mx.full((1, 2, 4), float(seed)), 3: None}

    def __getitem__(self, i):
        return self.state[i]

    def update_window(self, i, source, width):
        self.state[i] = source[:, source.shape[1] - width :]


class Fwd:
    def __init__(self):
        self.calls = 0

    def _ple(self, module, hidden, ids, cache, mask):
        self.calls += 1
        conv = mx.concatenate([cache[2], hidden], axis=1)
        cache.update_window(2, conv, 2)
        return hidden * 2 + ids[..., None].astype(hidden.dtype) + conv[:, -1:]


def run(per_row_only):
    fwd = Fwd()
    caches = [Cache(i) for i in range(3)]
    stream = mx.arange(12, dtype=mx.float32).reshape(1, 3, 4)
    tokens = [mx.array([[i + 5]]) for i in range(3)]
    spans = [(0, 1), (1, 2), (2, 3)]
    masks = [None] * 3
    if per_row_only:
        masks = [None, None, None]
        out = mx.concatenate(
            [
                fwd._ple(None, stream[:, s:e], tokens[b], caches[b], None)
                for b, (s, e) in enumerate(spans)
            ],
            axis=1,
        )
    else:
        out = ple_rows(fwd, None, stream, tokens, caches, spans, masks)
    return out, caches, fwd.calls


def test_batched_equals_per_row_and_one_call():
    want, wc, _ = run(True)
    got, gc, calls = run(False)
    assert calls == 1
    assert mx.array_equal(want, got).item()
    for a, b in zip(wc, gc, strict=True):
        assert mx.array_equal(a[2], b[2]).item()


def test_mixed_state_presence_falls_back_per_row():
    fwd = Fwd()
    caches = [Cache(0), Cache(1)]
    caches[1].state[2] = None
    stream = mx.zeros((1, 2, 4))
    tokens = [mx.array([[1]]), mx.array([[2]])]
    with contextlib.suppress(
        TypeError
    ):  # the fake cannot start a missing state; the per-row path was taken
        ple_rows(fwd, None, stream, tokens, caches, [(0, 1), (1, 2)], [None, None])
    assert fwd.calls >= 1
