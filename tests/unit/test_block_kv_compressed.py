"""KVCompressor (kind ``compressed``): entries equal the upstream Compressor's prompt pass whatever the chunking,
rows are independent, the slot holds the entries (CPU float32, tiny randomly initialised upstream module)."""

from __future__ import annotations

import copy

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_vlm")

from mlx_vlm.models.cache import PoolingCache  # noqa: E402
from mlx_vlm.models.deepseek_v4.config import ModelConfig  # noqa: E402
from mlx_vlm.models.deepseek_v4.language import Compressor  # noqa: E402

from yunshu_engine.blocks import registry  # noqa: E402
from yunshu_engine.round_driver.batch import KVPlan, Slots  # noqa: E402

HID, HEAD_DIM = 32, 16


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def tiny(ratio: int, seed: int = 0):
    mx.random.seed(seed)
    cfg = ModelConfig(
        hidden_size=HID,
        head_dim=HEAD_DIM,
        qk_rope_head_dim=8,
        num_hidden_layers=2,
        compress_ratios=[0, ratio],
        max_position_embeddings=512,
    )
    comp = Compressor(cfg, ratio, HEAD_DIM)
    comp.ape = mx.random.normal(comp.ape.shape) * 0.5
    comp.wkv.weight = mx.random.normal(comp.wkv.weight.shape) * 0.3
    comp.wgate.weight = mx.random.normal(comp.wgate.weight.shape) * 0.3
    mx.eval(comp.parameters())
    return comp, {"compress_ratios": [0, ratio]}


def row_lane(module, x):
    """Row-exact linear, like blocks.linear.row_exact: each row on its own."""
    return mx.concatenate([module(x[i : i + 1]) for i in range(x.shape[0])], axis=0)


class RowExact(nn.Module):
    """A linear applied row by row (the engine's lane form): a batched matmul on CPU is not bit-equal to the same
    rows one at a time, which is a property of the linear, not of the compressor."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def __call__(self, x):
        return mx.concatenate(
            [self.inner(x[:, i : i + 1]) for i in range(x.shape[1])], axis=1
        )


def reference(comp, x):
    """The module's own prompt pass over x [L, D] (its projections row-exact): the entries it caches."""
    comp = copy.copy(comp)
    comp.wkv, comp.wgate = RowExact(comp.wkv), RowExact(comp.wgate)
    pc = PoolingCache(comp.compress_ratio)
    out = comp(x[None], pc, 0)
    mx.eval(out)
    return out[0]


def run(block, xs, window, slot=0, cache=None, n0=0):
    """Feed ``xs`` [L, D] to the block ``window`` tokens at a time; return the final entries."""
    ent = None
    for s in range(0, xs.shape[0], window):
        w = xs[s : s + window]
        plan = KVPlan.make([slot], [n0 + s], w.shape[0])
        ents, _ = block(w, plan, row_lane, cache)
        ent = ents[0]
    return ent


def test_registered_and_spec():
    comp, cfg = tiny(4)
    block = registry.bind("kv", "compressed", comp, cfg, 1)
    assert type(block).kind == "compressed"
    assert type(block).invariance.split_invariant is False
    spec = block.kv_spec()
    assert (spec.kind, spec.compress_ratio, spec.head_dim) == (
        "compressed",
        4,
        HEAD_DIM,
    )


@pytest.mark.parametrize("ratio", [4, 128])
@pytest.mark.parametrize("window", [1, 3, "ratio", 100])
def test_entries_equal_module_prompt_pass_for_any_chunking(ratio, window):
    comp, cfg = tiny(ratio)
    block = registry.bind("kv", "compressed", comp, cfg, 1)
    L = 3 * ratio + 2
    xs = mx.random.normal((L, HID))
    w = ratio if window == "ratio" else window
    got = run(block, xs, w)
    want = reference(comp, xs)
    assert got.shape == want.shape == (3, HEAD_DIM)
    assert mx.array_equal(got, want).item()


def test_tail_holds_the_unfinished_group():
    comp, cfg = tiny(4)
    block = registry.bind("kv", "compressed", comp, cfg, 1)
    xs = mx.random.normal((6, HID))
    plan = KVPlan.make([0], [0], 6)
    ents, tails = block(xs, plan, row_lane, None)
    assert ents[0].shape == (1, HEAD_DIM)
    assert tails[0].shape == (2, comp.wkv.weight.shape[0])
    assert mx.array_equal(tails[0], row_lane(comp.wkv, xs[4:])).item()


def test_slot_holds_entries_and_rows_do_not_affect_each_other():
    comp, cfg = tiny(4)
    ratio, L = 4, 10
    xs = [mx.random.normal((L, HID)) for _ in range(3)]
    solo = []
    for x in xs:
        block = registry.bind("kv", "compressed", comp, cfg, 1)
        cache = Slots(2)
        cache.alloc()
        cache.reserve(64)
        solo.append(run(block, x, 1, slot=0, cache=cache))
        assert mx.array_equal(cache.k[1][0, 0, : L // ratio], reference(comp, x)).item()
    block = registry.bind("kv", "compressed", comp, cfg, 1)
    cache = Slots(2)
    slots = [cache.alloc() for _ in range(3)]
    cache.reserve(64)
    for t in range(L):
        plan = KVPlan.make(slots, [t] * 3, 1)
        ents, _ = block(
            mx.concatenate([x[t : t + 1] for x in xs]), plan, row_lane, cache
        )
    for b in range(3):
        assert mx.array_equal(ents[b], solo[b]).item()
        assert mx.array_equal(
            cache.k[1][slots[b], 0, : L // ratio], reference(comp, xs[b])
        ).item()


def test_unseeded_row_mid_stream_is_an_error():
    comp, cfg = tiny(4)
    block = registry.bind("kv", "compressed", comp, cfg, 1)
    with pytest.raises(RuntimeError):
        block(mx.random.normal((1, HID)), KVPlan.make([0], [5], 1), row_lane, None)
