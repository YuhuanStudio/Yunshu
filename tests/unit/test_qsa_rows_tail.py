"""The batched QSA decode tail (flashnext.qsa_rows + qwen4_attn_prologue.qk_norm_rope_rows).

The orchestration on CPU with the Metal rope kernel stubbed: every eligibility decline keeps the
base per-row flow, the eligible rows take the hoisted tail through a per-row closure that shadows
``attention._prepare_projected_qkv`` (set and removed around the loop, removed even when a row
raises), the closure hands each row its own precomputed slice and runs the base method's gate /
values / cache-update lines, and an unexpected call at row time falls the row back to the base
method. The tail's bits on Metal are gap27's gate (old chain per row vs the batched new chain,
bit-identical at production shapes); the rms_norm plumbing (eps, the cached fp32 ``1 + weight``
scale) is pinned here against the decomposed chain within one bf16 ulp, as the fused-norm port's
test does.
"""

import pytest

from yunshu_engine import engagement

mx = pytest.importorskip("mlx.core")

from types import SimpleNamespace  # noqa: E402

from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402
from yunshu_engine.arch.qwen4.kernels import qwen4_attn_prologue as prologue  # noqa: E402

language = pytest.importorskip(
    "mlx_vlm.models.qwen4_exp.language",
    reason="the installed mlx-vlm has no Qwen4 language module",
)
QSAKVCache = language.QSAKVCache

D, H, HKV = 256, 16, 2
ROT = 64
TOPK, RATIO = 512, 4  # the production indexer: dense while (index_len + 1) // 4 <= 512
EPS = 1e-6
ROWS = 8


class _StubKernel:
    """Stands in for the Metal rope kernel: the normed rows in the kernel's output layout
    (``[B, heads, L, D]``), unchanged. The rope tail's bit-identity is gap27's gate."""

    def __call__(
        self, inputs, template, grid, threadgroup, output_shapes, output_dtypes
    ):
        qn, kn = inputs[0], inputs[1]
        return qn.transpose(0, 2, 1, 3), kn.transpose(0, 2, 1, 3)


@pytest.fixture(autouse=True)
def cpu_and_rope_stub(monkeypatch):
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(prologue, "_rope_kernel", lambda: _StubKernel())
    yield
    mx.set_default_device(previous)


def _norm(seed):
    mx.random.seed(seed)
    return (mx.random.normal((D,)) * 0.1).astype(mx.bfloat16)


class _FakeAttention:
    """The attributes the plan reads, plus a base ``_prepare_projected_qkv`` that records its
    calls: the fallback defense and every declined row route here, so a test can tell the two
    flows apart by what came back."""

    def __init__(self):
        self.indexer = SimpleNamespace(
            index_qk_proj=object(), block_topk=TOPK, compress_ratio=RATIO
        )
        self.q_proj = object()
        self.k_proj = object()
        self.v_proj = object()
        self.num_attention_heads = H
        self.num_key_value_heads = HKV
        self.q_norm = SimpleNamespace(weight=_norm(11), eps=EPS)
        self.k_norm = SimpleNamespace(weight=_norm(12), eps=EPS)
        self.rotary_emb = SimpleNamespace(
            inv_freq=1.0
            / (10000.0 ** (mx.arange(ROT // 2, dtype=mx.float32) / (ROT // 2))),
            position_selector=(mx.arange(ROT // 2) % 3).astype(mx.int32),
            dim=ROT,
            fused_apply=True,
        )
        self.base_calls: list = []

    def _prepare_projected_qkv(
        self, q_proj, keys, values, cache, position_ids, position_embeddings, mask
    ):
        self.base_calls.append((tuple(q_proj.shape), mask))
        # the base method's five-part return, marked so a test can tell the flows apart
        return ("base", tuple(q_proj.shape), mask, None, mask)


class _FakeFwd:
    """The forward object qsa_rows drives: the projections hand back production-shaped stacks,
    and ``_qsa_attention`` mirrors the real one's call order (index projection, q/k/v, the tail
    method) so the interception and the shadow are exercised as in production."""

    def __init__(self, packed):
        self._packed = packed
        self._index_out = mx.zeros((packed[0].shape[0], 1, 8), dtype=mx.bfloat16)

    def _linear(self, lin, x):
        return self._index_out

    def _linears(self, lins, x):
        return self._packed

    def _qsa_attention(self, attention, hidden, cache, position_ids, mask):
        projected = self._linear(attention.indexer.index_qk_proj, hidden)
        assert projected.shape[0] == 1  # the interception handed this row its slice
        q, k, v = self._linears(
            (attention.q_proj, attention.k_proj, attention.v_proj), hidden
        )
        queries, keys, values, gate, m2 = attention._prepare_projected_qkv(
            q, k, v, cache, position_ids, None, mask
        )
        return queries


def _inputs(rows=ROWS, index_len=500):
    mx.random.seed(77)
    q_stack = (mx.random.normal((rows, 1, H * 2 * D)) * 0.5).astype(mx.bfloat16)
    k_stack = (mx.random.normal((rows, 1, HKV * D)) * 0.5).astype(mx.bfloat16)
    v_stack = (mx.random.normal((rows, 1, HKV * D)) * 0.5).astype(mx.bfloat16)
    positions = [mx.array([[211 + 37 * b]], dtype=mx.int64) for b in range(rows)]
    caches = []
    for _ in range(rows):
        cache = QSAKVCache()
        cache.index_keys = (
            mx.zeros((1, index_len, 64), dtype=mx.bfloat16)
            if index_len is not None
            else None
        )
        caches.append(cache)
    return (q_stack, k_stack, v_stack), positions, caches


def _run(qsa_rows_args, attention):
    (fwd, packed, positions, caches, masks, width) = qsa_rows_args
    mixed = mx.zeros((1, width * len(positions), 16), dtype=mx.bfloat16)
    spans = [(b * width, (b + 1) * width) for b in range(len(positions))]
    return flashnext.qsa_rows(fwd, attention, mixed, spans, caches, positions, masks)


def _args(packed=None, positions=None, caches=None, masks=None, width=1):
    if packed is None:
        packed, positions, caches = _inputs()
    if masks is None:
        masks = [None] * len(positions)
    fwd = _FakeFwd(packed)
    attention = _FakeAttention()
    return (fwd, packed, positions, caches, masks, width), attention


def test_declines_keep_the_base_flow():
    reasons = {
        "verify width": dict(width=2),
        "a lone row": None,  # built below: one row
        "a mask": None,  # built below
        "a sparse row": None,  # built below
        "3-D positions": None,  # built below
        "another cache type": None,  # built below
    }
    for name, kw in reasons.items():
        packed, positions, caches = _inputs()
        masks = [None] * ROWS
        if name == "a lone row":
            packed = (packed[0][:1], packed[1][:1], packed[2][:1])
            positions, caches, masks = positions[:1], caches[:1], masks[:1]
        elif name == "a mask":
            masks[3] = mx.ones((1, 5), dtype=mx.bfloat16)
        elif name == "a sparse row":
            _, positions, caches = _inputs(index_len=3000)
        elif name == "3-D positions":
            # every row a picture row: one batch, and the plan declines it (one among text rows gets its own batch,
            # test_audit_b480 and test_qsa_rows_by_width_metal)
            positions = [mx.zeros((3, 1, 1), dtype=mx.int64) for _ in positions]
        elif name == "another cache type":
            caches[5] = object()
        args, attention = _args(packed, positions, caches, masks, **(kw or {}))
        before = flashnext._TAIL_OFF[0]
        out = _run(args, attention)
        assert out == ["base"] * len(positions), name
        assert len(attention.base_calls) == len(positions), name
        counted = name not in ("verify width", "a lone row")
        assert (flashnext._TAIL_OFF[0] - before == 1) == counted, name
        assert "_prepare_projected_qkv" not in attention.__dict__


def test_eligible_rows_take_the_batched_tail():
    args, attention = _args()
    on_before = flashnext._TAIL_ON[0]
    calls_before = engagement.value("qsa.prologue.rows_calls")
    out = _run(args, attention)
    assert all(isinstance(o, mx.array) for o in out)
    assert all(tuple(o.shape) == (1, H, 1, D) for o in out), [o.shape for o in out]
    assert (
        attention.base_calls == []
    )  # every row went through the shadow, none through the base
    assert flashnext._TAIL_ON[0] - on_before == 1
    assert engagement.value("qsa.prologue.rows_calls") - calls_before == 1
    # the shadow is gone once the loop is done: the class method is what a later call resolves
    assert "_prepare_projected_qkv" not in attention.__dict__
    assert (
        type(attention)._prepare_projected_qkv is _FakeAttention._prepare_projected_qkv
    )


def test_the_closure_falls_back_on_an_unexpected_call():
    packed, positions, caches = _inputs()
    attention = _FakeAttention()
    current = {"row": (positions[0], 0)}
    prep = flashnext._plan_rows_tail(
        attention, packed, positions, [None] * ROWS, caches, current
    )
    assert prep is not None
    q_proj, keys, values = packed[0][3:4], packed[1][3:4], packed[2][3:4]
    # a mask at row time (the sparse selection path): the base method takes the row
    mask = mx.ones((1, 5), dtype=mx.bfloat16)
    out = prep(q_proj, keys, values, caches[3], positions[3], None, mask)
    assert out[0] == "base" and attention.base_calls[-1][1] is mask
    # position embeddings at row time: likewise
    out = prep(q_proj, keys, values, caches[3], positions[3], object(), None)
    assert out[0] == "base"


def test_the_closure_runs_the_bases_own_lines():
    packed, positions, caches = _inputs()
    attention = _FakeAttention()
    current = {"row": (positions[0], 0)}
    prep = flashnext._plan_rows_tail(
        attention, packed, positions, [None] * ROWS, caches, current
    )

    class RecordingCache(QSAKVCache):
        def __init__(self):
            super().__init__()
            self.fetched = None

        def update_and_fetch(self, keys, values):
            self.fetched = (keys, values)
            return keys, values

    cache = RecordingCache()
    cache.index_keys = mx.zeros((1, 500, 64), dtype=mx.bfloat16)
    current["row"] = (positions[4], 4)
    q_proj = packed[0][4 : 4 + 1]
    queries, keys, values, gate, mask = prep(
        q_proj, packed[1][4:5], packed[2][4:5], cache, positions[4], None, None
    )
    assert mask is None
    assert tuple(queries.shape) == (1, H, 1, D)
    # the cache got this row's roped keys and the transposed values
    assert cache.fetched is not None
    assert tuple(cache.fetched[0].shape) == (1, HKV, 1, D)
    assert tuple(cache.fetched[1].shape) == (1, HKV, 1, D)
    assert keys is cache.fetched[0] and values is cache.fetched[1]
    # the gate is the base's split of this row's q projection, bit for bit
    _, want = mx.split(q_proj.reshape(1, 1, H, -1), 2, axis=-1)
    assert bool(mx.array_equal(gate, want.reshape(1, 1, -1)))
    assert tuple(keys.shape) == (1, HKV, 1, D)


def test_the_shadow_is_removed_when_a_row_raises():
    args, attention = _args()
    fwd = args[0]

    def boom(self, a, hidden, cache, position_ids, mask):
        raise RuntimeError("row failed")

    original = _FakeFwd._qsa_attention
    _FakeFwd._qsa_attention = boom
    try:
        with pytest.raises(RuntimeError, match="row failed"):
            _run(args, attention)
    finally:
        _FakeFwd._qsa_attention = original
    assert "_prepare_projected_qkv" not in attention.__dict__
    assert "_linear" not in fwd.__dict__ and "_linears" not in fwd.__dict__


def test_the_rms_norm_tail_matches_the_decomposed_chain():
    # the plumbing gap26 proved on Metal (eps, the cached fp32 1+w scale, the last-dtype rounding):
    # on CPU within one bf16 ulp of the decomposed chain, over the production tail views
    mx.random.seed(555)
    attention = _FakeAttention()
    packed, positions, caches = _inputs(rows=4)
    q_stack, k_stack = packed[0], packed[1]
    pos_stack = mx.concatenate(positions, axis=0)
    q_out, k_out = prologue.qk_norm_rope_rows(attention, q_stack, k_stack, pos_stack)

    def decomposed(x, weight):
        y = x.astype(mx.float32)
        y = y * mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + EPS)
        return (y * (1.0 + weight.astype(mx.float32))).astype(mx.bfloat16)

    q_view = q_stack.reshape(4, 1, H, 2 * D)[..., :D]
    k_view = k_stack.reshape(4, 1, HKV, D)
    mx.eval(q_out, k_out)
    q_want = decomposed(q_view, attention.q_norm.weight).transpose(0, 2, 1, 3)
    k_want = decomposed(k_view, attention.k_norm.weight).transpose(0, 2, 1, 3)
    for got, want in ((q_out, q_want), (k_out, k_want)):
        diff = mx.abs(got.astype(mx.float32) - want.astype(mx.float32))
        scale = mx.maximum(mx.abs(want.astype(mx.float32)), 1e-3)
        assert bool(mx.all(diff <= scale * (2.0**-7))), float(mx.max(diff))


def test_the_scale_cache_is_shared_with_the_fused_norm_port():
    attention = _FakeAttention()
    weight = attention.q_norm.weight
    from yunshu_engine.arch.qwen4.kernels import fused_rms_norm as frn

    scale = frn._scale(attention.q_norm)
    assert bool(mx.array_equal(scale, 1.0 + weight.astype(mx.float32)))
    again = frn._scale(attention.q_norm)
    assert again is scale  # cached per weight identity, the same cache __call__ uses
