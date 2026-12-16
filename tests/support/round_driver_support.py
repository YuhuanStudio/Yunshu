"""Shared helpers of test_round_driver.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import pytest

from tests.support.driver_layers import layer_for
from yunshu_engine.blocks import span as _span

mx = pytest.importorskip("mlx.core")


def _tiny():
    """The 27B's kernel set on a tiny Qwen3.5 (128-dim GDN heads, batch-invariant verify kernels
    installed, lane projections) plus an MTP head: every decode forward runs the production arithmetic."""
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.config import Qwen3_5MTPConfig
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp import (
        Qwen3_5MTPDraftModel,
    )
    from scripts.research.phaseb_verify import tiny as verify_tiny

    lm, _ = verify_tiny()
    # production serves with the dense-lane route off (a prompt tail turns it on for its own forward)
    from yunshu_engine.blocks import kv as ragged_kv

    ragged_kv.set_dense_lane(False)
    cfg = dict(
        model_type="qwen3_5",
        hidden_size=256,
        intermediate_size=512,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_hidden_layers=4,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=512,
        num_key_value_heads=1,
        max_position_embeddings=4096,
        head_dim=256,
        tie_word_embeddings=False,
    )
    mx.random.seed(3)
    drafter = Qwen3_5MTPDraftModel(
        Qwen3_5MTPConfig(text_config={**cfg, "mtp_num_hidden_layers": 1})
    )
    drafter.set_dtype(mx.bfloat16)
    mx.eval(drafter.parameters())
    return lm, drafter


@pytest.fixture(autouse=True)
def one_atom_prefill_segments(monkeypatch, request):
    """The tiny model's prefill is not split-invariant (the 27B's NAX / BQ32 / chunked-GDN prefill is):
    a segment that merges atoms only while no row decodes would make a row's solo and beside-others
    prefills differ. One atom per segment pins prefill, so these tests isolate the decode forwards."""
    from yunshu_engine.round_driver.composed import ComposedLayer

    if any(k in request.node.name for k in ("atoms", "prompt_tail")):
        return  # these tests are about how segments merge
    original = ComposedLayer.span_end

    def span_end(self, row, start, budget, *, atom, scoring=False):
        if self.name != "qwen3_5":  # only the packed layer's plan is pinned
            return original(self, row, start, budget, atom=atom, scoring=scoring)
        return _span.cut(row, start, atom, tail=True)

    monkeypatch.setattr(ComposedLayer, "span_end", span_end)


@pytest.fixture(scope="module", autouse=True)
def restore_probe_lane_mode():
    # the production tiny model enables a process-global dense-lane route
    from yunshu_engine.blocks import kv as ragged_kv

    previous = ragged_kv._STATE["dense_lane"]
    yield
    ragged_kv.set_dense_lane(previous)


@pytest.fixture(scope="module")
def tiny():
    from yunshu_engine.kernels.ragged_attention import tile_ready

    if not mx.metal.is_available() or not tile_ready():
        pytest.skip("needs M5-class tensor ops")
    return _tiny()


PROMPTS = [
    list(range(3, 8)),
    [(7 * i + 11) % 500 for i in range(700)],  # two prefill chunks
    [(13 * i + 5) % 500 for i in range(40)],
]

N = 24


class _Budget:
    """Forces tokens 1, 2 after the 6th generated token (like the thinking
    budget's "\\n</think>")."""

    def __init__(self):
        self.n, self.queue, self.forced = 0, [], None

    def __call__(self, tok):
        self.n += 1
        if self.n == 6:
            self.queue = [1, 2]
        self.forced = self.queue.pop(0) if self.queue else None

    def pop_forced_token_id(self):
        f, self.forced = self.forced, None
        return f


def _pin_window_depths():
    """Pin drafted window depths for a wrong=True oracle run; returns a restore callable.

    The wrong oracle corrupts position ``j = (generated + handle) % len(got)``: at depth 1 that
    is always 0, so every draft is rejected, the per-row acceptance EMAs (rate 0.15) fall under
    ``probe_min_rate`` (0.6) and the probe/re-probe gates close, while the bootstrap seed round
    has already measured the only key — an absorbing depth-1-reject basin. The allocator's grant
    sits on a knife edge priced from measured wall time (a window pays while its ms stays under
    roughly 4.3x the chain's ms per depth), so sustained -n 8 load flips it: 12-17 gate run 5,
    gw6 — inflated step times priced every window out, ``accepted`` stayed 0 while ``got == ref``
    held (the state continuation these tests are about was never broken). The allocator has its
    own tests (``test_allocate_*``, ``test_chain_probabilities``); an invariance test must not
    depend on its coin flip. Depths 2/3/4 by row position keep windows of different lengths with
    the corrupt position varying by row and step — partial acceptance at any load."""
    from yunshu_engine.round_driver import driver as drv

    def pinned(
        fixed_rows, probs, cost_ms, max_rows, chain_ms=0.0, prev=None, hysteresis=0.05
    ):
        return [min(2 + (s % 3), len(p)) if p else 0 for s, p in enumerate(probs)]

    saved = drv.allocate, drv.RoundDriver._probe_depth
    drv.allocate = pinned
    drv.RoundDriver._probe_depth = lambda *a, **k: None

    def restore():
        drv.allocate, drv.RoundDriver._probe_depth = saved

    return restore


def _run(
    lm, drafter, prompts, *, stagger=False, oracle=None, budget=False, wrong=False
):
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    d = RoundDriver(lm, layer=layer_for(lm), drafter=drafter, stop_tokens=set())
    if oracle is not None:
        # drafts that are always right: the reference continuation
        def draft(rows, heads, depths, first=None):
            out = []
            for row, depth in zip(rows, depths, strict=True):
                ref = oracle[row.req.handle]
                got = list(ref[row.generated : row.generated + depth])
                if wrong and got:
                    # right up to a position that varies by row and step
                    j = (row.generated + row.req.handle) % len(got)
                    got[j] = (got[j] + 1) % 500
                out.append(mx.array(got, dtype=mx.int32))
            return out

        d.head.draft = draft
    out = {i: [] for i in range(len(prompts))}
    todo = list(range(len(prompts)))

    def add(i):
        d.add(Request(prompts[i], N, handle=i, budget=_Budget() if budget else None))

    if not stagger:
        for i in todo:
            add(i)
        todo = []
    restore = _pin_window_depths() if wrong else None
    try:
        steps = 0
        while d.busy() or todo:
            if todo and steps % 2 == 0:
                add(todo.pop(0))
            for e in d.step():
                out[e.handle].append(e.token)
            steps += 1
    finally:
        if restore is not None:
            restore()
    return [out[i] for i in range(len(prompts))], d
