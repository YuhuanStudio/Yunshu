"""The batched QSA decode selection plan (qsa_fused_select.plan_rows_selection, wired in
flashnext.qsa_rows; SPEC-27 lever e1).

The orchestration on CPU with the two Metal kernels stubbed (the per-slot score kernel, the
select kernel): every eligibility decline keeps the base per-row flow with the caches untouched,
the eligible batch takes one plan whose pass-1 prep leaves every cache in the state the base
flow's prep would, a dense or verify-discarded row is planned None without scoring, a sparse row's
shadow answers with its own picks, the shadow is installed and removed around the row loop (removed
even when a row raises), and a call outside the planned rows fails the step instead of appending
the row's indexer keys twice. The plan's bits on Metal are this file's gated comparison: the
batched plan against the per-row ``select_from_projected`` over the same prep -- exact on the
all-zero projected (every score zero, the tie-break decides both arms) and exact through the
score-kernel decline fallback (the base flow's own fp32 scoring from the same artifacts); the
batched kernel's arithmetic against the matmul is test_qsa_score_slots' gate and the served
equivalence is the quality gate's.
"""

import pytest

from yunshu_engine import engagement
from yunshu_engine.kernels import select

mx = pytest.importorskip("mlx.core")

from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402
from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as fused  # noqa: E402
from yunshu_engine.arch.qwen4.kernels import qsa_score_slots  # noqa: E402

language = pytest.importorskip(
    "mlx_vlm.models.qwen4_exp.language",
    reason="the installed mlx-vlm has no Qwen4 language module",
)
QSAKVCache = language.QSAKVCache

TOPK, RATIO = (
    512,
    4,
)  # the production indexer's budget shape: dense while key_len // 4 <= 512
SPARSE_START = (
    TOPK + 1
) * RATIO  # 2052: the boundary _qsa_attention splits a window at
DIM, HEADS, KV_HEADS = 128, 4, 1
QK_DIM = (HEADS + KV_HEADS) * DIM
EPS = 1e-6


def _declines(who: str) -> dict[str, int]:
    return {
        r: n
        for (op, impl, r), n in select.declines().items()
        if (op, impl) == ("qsa", who)
    }


class IdentityRotary:
    def apply_rotary(self, x, y, position_ids, unsqueeze_dim):
        return x, y


class _StubScoreKernel:
    """Stands in for the per-slot score kernel: the fp32 matmul the kernel replaces, per slot,
    over the same flat inputs. The kernel's bits are test_qsa_score_slots' gate; both arms of a
    CPU comparison would run this same arithmetic, so a pick difference is the orchestration's."""

    def __call__(self, inputs, grid, threadgroup, output_shapes, output_dtypes):
        q, meta = inputs[0], inputs[1]
        pools = inputs[2:]
        nb_max = int(meta[0])
        c = grid[2]
        t = output_shapes[0][0] // (c * qsa_score_slots.HEADS * nb_max)
        qm = q.reshape(c, qsa_score_slots.HEADS, t, qsa_score_slots.DIM).astype(
            mx.float32
        )
        sheets = []
        for b in range(c):
            s = qm[b] @ pools[b].astype(mx.float32).T
            pad = nb_max - s.shape[2]
            if pad:
                s = mx.concatenate([s, mx.zeros((HEADS, t, pad), mx.float32)], axis=2)
            sheets.append(s)
        return (mx.concatenate(sheets, axis=0).reshape(-1),)


def _stub_select_blocks(raw, complete, top_k, divisor):
    """Stands in for the select kernel: the same contract (relu head-sum over the divisor, blocks
    at or past the complete count out, equal scores to the higher index, the picks ascending with
    -1 first). The kernel's bits are test_qsa_fused_select's gate; both arms run this one
    function, so a pick difference is the orchestration's, not the selection's."""
    scores = mx.sum(mx.maximum(raw, 0), axis=1).astype(mx.float32) / divisor
    complete = complete.astype(mx.int32)
    mx.eval(scores, complete)  # eval materializes in place and returns None
    s = np.array(scores, dtype=np.float32)
    c = np.array(complete, dtype=np.int32)
    b, t, blocks = s.shape
    out = np.full((b, t, top_k), -1, dtype=np.int32)
    for i in range(b):
        for j in range(t):
            valid = min(int(c[i, j]), blocks)
            if valid <= 0:
                continue
            need = min(top_k, valid)
            # ties to the higher index: order by (score, index) descending, take the cut
            order = np.lexsort((-np.arange(valid), -s[i, j, :valid]))[:need]
            out[i, j, :need] = np.sort(order)
    return mx.array(out)


@pytest.fixture
def cpu(monkeypatch):
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(qsa_score_slots, "_kernel", lambda t: _StubScoreKernel())
    monkeypatch.setattr(fused, "select_blocks", _stub_select_blocks)
    yield
    mx.set_default_device(previous)


@pytest.fixture
def on_metal():
    if not mx.metal.is_available():
        pytest.skip("the batched score and select kernels are Metal")
    previous = mx.default_device()
    mx.set_default_device(mx.gpu)  # mx.metal is the module; the device is mx.gpu
    yield
    mx.set_default_device(previous)


def _indexer():
    cfg = SimpleNamespace(
        indexer_n_heads=HEADS,
        indexer_kv_heads=KV_HEADS,
        indexer_head_dim=DIM,
        indexer_budget=TOPK * RATIO,
        indexer_compress_ratio=RATIO,
        hidden_size=DIM,
        rms_norm_eps=EPS,
    )
    return language.Qwen4ExpQSAIndexer(cfg, IdentityRotary())


def _keys(length, seed):
    mx.random.seed(seed)
    return (mx.random.normal((1, length, DIM)) * 0.5).astype(mx.bfloat16)


def _projected(rows, width, seed, dtype=mx.bfloat16):
    mx.random.seed(seed)
    return (mx.random.normal((rows, width, QK_DIM)) * 0.5).astype(dtype)


def _cache(length, raw):
    cache = QSAKVCache()
    kv = mx.zeros((1, 1, length, 1), dtype=mx.bfloat16)
    cache.update_and_fetch(kv, kv)
    cache.update_indexer(raw, mx.arange(length, dtype=mx.int32)[None])
    return cache


def _batch(lengths, width, keys=None, projected=None):
    """Fresh per-row caches, positions and (by default zero) projections for one arm."""
    if keys is None:
        keys = [_keys(n, 100 + n) for n in lengths]
    if projected is None:
        projected = mx.zeros((len(lengths), width, QK_DIM), mx.bfloat16)
    caches = [_cache(n, k) for n, k in zip(lengths, keys, strict=True)]
    positions = [mx.arange(n, n + width, dtype=mx.int32)[None] for n in lengths]
    return projected, caches, positions, keys


def _base_arm(lengths, width, keys, projected):
    """The per-row flow the plan must preserve: each row's own ``select_from_projected`` on its
    own cache (the fused method called directly -- the class patch is another test's business)."""
    indexer = _indexer()
    _, caches, positions, _ = _batch(lengths, width, keys, projected)
    sels = [
        fused.select_from_projected(indexer, projected[b : b + 1], c, p)
        for b, (c, p) in enumerate(zip(caches, positions, strict=True))
    ]
    return indexer, sels, caches


def _plan_arm(lengths, width, keys, projected, indexer=None):
    indexer = indexer if indexer is not None else _indexer()
    _, caches, positions, _ = _batch(lengths, width, keys, projected)
    current: dict = {}
    shadow = fused.plan_rows_selection(
        SimpleNamespace(indexer=indexer),
        projected,
        caches,
        positions,
        [None] * len(lengths),
        width,
        current,
    )
    assert shadow is not None
    sels = []
    for b in range(len(lengths)):
        current["row"] = (width, b)
        sels.append(shadow(projected[b : b + 1], caches[b], positions[b]))
    return sels, caches


def _assert_same(base_sels, plan_sels, base_caches, plan_caches):
    """The plan's answer per row is the base flow's answer: the same None-ness (a None means the
    base flow's dense early-return or the verify discard ``_qsa_attention`` applies after a
    scored selection -- the plan skips scoring exactly those rows), the same picks, the same
    namespace fields, and the same cache state (pass 1 ran the base flow's own prep)."""
    for b, (bs, ps) in enumerate(zip(base_sels, plan_sels, strict=True)):
        assert bs is not None or b == 0, (
            "the reference arm should score every row it was given"
        )
        discarded = bs is None or bs.key_len // RATIO <= TOPK
        assert (ps is None) == discarded, f"row {b}"
        if ps is None:
            continue
        assert tuple(ps.selected_blocks.shape) == tuple(bs.selected_blocks.shape)
        assert bool(mx.array_equal(ps.selected_blocks, bs.selected_blocks)), (
            f"row {b} picks"
        )
        for field in ("query_ends", "complete_counts", "left_padding"):
            assert bool(mx.array_equal(getattr(ps, field), getattr(bs, field))), (
                f"row {b} {field}"
            )
        assert ps.key_len == bs.key_len and ps.zero_padding == bs.zero_padding, (
            f"row {b}"
        )
    for bc, pc in zip(base_caches, plan_caches, strict=True):
        # index_offset: the capacity-patched cache's own counter; upstream's cache has none (the
        # plan reads it exactly as _qsa_attention does, falling back to the main offset), and
        # index_keys' logical length is the append count under either cache
        assert pc.index_keys.shape[1] == bc.index_keys.shape[1]
        assert getattr(pc, "index_offset", 0) == getattr(bc, "index_offset", 0)
        assert pc.offset == bc.offset
        assert bool(mx.array_equal(pc.index_keys, bc.index_keys))
        assert bool(mx.array_equal(pc.index_position_ids, bc.index_position_ids))
        assert getattr(pc, "index_block_ratio", None) == getattr(
            bc, "index_block_ratio", None
        )
        bk_b = getattr(bc, "index_block_keys", None)
        bk_p = getattr(pc, "index_block_keys", None)
        assert (bk_b is None) == (bk_p is None)
        if bk_b is not None:
            assert bool(mx.array_equal(bk_b, bk_p))


def test_declines_keep_the_base_flow(cpu):
    """Every eligibility miss declines the whole batch before any cache is touched."""
    cases = [
        # (decline reason, lengths, width, mutation)
        (
            "shape",
            [3000, 3400],
            3,
            {},
        ),  # a verify width splits into ordered pairs upstream
        ("shape", [3000], 1, {}),  # a lone row
        ("shape", [3000] * 13, 1, {}),  # more rows than the kernel's named banks
        ("projections", [2600, 3400], 1, {"dtype": mx.float32}),
        ("row contract: mask", [2600, 3400], 1, {"mask_row": 1}),
        ("row contract: positions", [2600, 3400], 1, {"pos3d_row": 1}),
        ("row contract: positions", [2600, 3400], 1, {"none_pos_row": 0}),
        ("row contract: cache type", [2600, 3400], 1, {"foreign_row": 1}),
        ("left padding", [2600, 3400], 1, {"pad_row": 1}),
        # the sparse-start split: the base flow reads the offset before its own append, the
        # plan's row loop reads it after pass 1 appended width keys -- either reading splitting
        # declines (a split at row time would hand one row's width-w plan to two width-1 calls)
        ("sparse-start split", [SPARSE_START - 2, 3000], 2, {}),
        ("sparse-start split", [SPARSE_START - 4, 3000], 2, {}),
        ("all dense", [1500, 1800], 1, {}),  # nothing to score
    ]
    for reason, lengths, width, mutation in cases:
        projected, caches, positions, _ = _batch(lengths, width)
        masks = [None] * len(lengths)
        if "dtype" in mutation:
            projected = projected.astype(mutation["dtype"])
        if "mask_row" in mutation:
            masks[mutation["mask_row"]] = mx.ones((1, width), mx.bfloat16)
        if "pos3d_row" in mutation:
            positions[mutation["pos3d_row"]] = mx.zeros((1, width, 1), mx.int32)
        if "none_pos_row" in mutation:
            positions[mutation["none_pos_row"]] = None
        if "foreign_row" in mutation:
            caches[mutation["foreign_row"]] = object()
        if "pad_row" in mutation:
            caches[mutation["pad_row"]].left_padding = mx.array([2])
        before = dict(_declines("planned"))
        calls_before = engagement.value("qsa.planned.calls")
        shadow = fused.plan_rows_selection(
            SimpleNamespace(indexer=_indexer()),
            projected,
            caches,
            positions,
            masks,
            width,
            {},
        )
        assert shadow is None, reason
        assert _declines("planned").get(reason, 0) == before.get(reason, 0) + 1, reason
        assert engagement.value("qsa.planned.calls") == calls_before, reason
        # no cache was touched: the decline happens before pass 1
        for c, n in zip(caches, lengths, strict=True):
            if isinstance(c, QSAKVCache):
                assert c.index_keys.shape[1] == n, reason


def test_plan_matches_the_per_row_flow(cpu):
    """The eligible batch: one plan, every row's answer the per-row flow's answer. The all-zero
    projection makes every score exactly zero in both arms, so the picks are the tie-break's --
    exact everywhere, stubs or kernels."""
    for width in (1, 2):
        lengths = [1500, 2600, 3400]  # the dense row, two sparse rows
        projected, _, _, keys = _batch(lengths, width)
        indexer, base_sels, base_caches = _base_arm(lengths, width, keys, projected)
        calls_before = engagement.value("qsa.planned.calls")
        rows_before = engagement.value("qsa.planned.rows")
        dense_before = engagement.value("qsa.planned.dense_rows")
        plan_sels, plan_caches = _plan_arm(lengths, width, keys, projected, indexer)
        assert engagement.value("qsa.planned.calls") == calls_before + 1
        assert (
            engagement.value("qsa.planned.dense_rows") == dense_before + 1
        )  # the width-1/2 dense row
        assert (
            engagement.value("qsa.planned.rows") == rows_before + 2
        )  # the two sparse rows scored batched
        assert (
            plan_sels[0] is None
        )  # planned None without scoring: the base flow discards it
        assert all(s is not None for s in plan_sels[1:])
        _assert_same(base_sels, plan_sels, base_caches, plan_caches)


def _verify_window_masks(caches, width):
    """The masks the served step hands ``qsa_rows``: the model's own mask builder on each row's cache."""
    window = mx.zeros((1, width, 8), mx.bfloat16)
    return [language._create_qwen3_5_attention_mask(window, c) for c in caches]


def test_a_two_position_step_is_planned_with_the_models_own_mask(cpu):
    """A packed MTP step is two positions per row, and the model's mask for two positions is the string
    "causal", not None: the plan takes it (the sparse path hands the kernel no mask and asks for causal
    attention either way; a dense row goes back to the base flow with the mask it came with). Served,
    this was 764 of 867 planned selections declined."""
    lengths = [2600, 3400]
    projected, caches, positions, keys = _batch(lengths, 2)
    masks = _verify_window_masks(caches, 2)
    assert masks == ["causal", "causal"]
    indexer, base_sels, base_caches = _base_arm(lengths, 2, keys, projected)
    current: dict = {}
    shadow = fused.plan_rows_selection(
        SimpleNamespace(indexer=indexer),
        projected,
        caches,
        positions,
        masks,
        2,
        current,
    )
    assert shadow is not None
    sels = []
    for b in range(len(lengths)):
        current["row"] = (2, b)
        sels.append(shadow(projected[b : b + 1], caches[b], positions[b]))
    _assert_same(base_sels, sels, base_caches, caches)


def test_a_left_padded_decode_mask_still_declines(cpu):
    projected, caches, positions, _ = _batch([2600, 3400], 1)
    before = _declines("planned").get("row contract: mask", 0)
    assert (
        fused.plan_rows_selection(
            SimpleNamespace(indexer=_indexer()),
            projected,
            caches,
            positions,
            [None, "left_padded_decode"],
            1,
            {},
        )
        is None
    )
    assert _declines("planned").get("row contract: mask", 0) == before + 1


def test_the_score_decline_falls_back_to_the_per_row_scoring(cpu):
    """A kernel decline after the prep scores each sparse row with the base flow's own fp32
    matmul from the same artifacts -- the picks are the base arm's bit for bit (same function,
    same inputs), on random projections this time."""
    lengths = [2600, 3400]
    projected, _, _, keys = _batch(lengths, 1, projected=_projected(2, 1, 9))
    indexer, base_sels, base_caches = _base_arm(lengths, 1, keys, projected)
    fallback_before = engagement.value("qsa.planned.fallback")
    import yunshu_engine.arch.qwen4.kernels.qsa_score_slots as slots

    original = slots.score_slots
    slots.score_slots = lambda *a, **k: None
    try:
        plan_sels, plan_caches = _plan_arm(lengths, 1, keys, projected, indexer)
    finally:
        slots.score_slots = original
    assert engagement.value("qsa.planned.fallback") == fallback_before + 2
    _assert_same(base_sels, plan_sels, base_caches, plan_caches)


def test_the_shadow_raises_outside_its_rows(cpu):
    lengths = [2600, 3400]
    projected, caches, positions, keys = _batch(lengths, 1)
    current: dict = {}
    shadow = fused.plan_rows_selection(
        SimpleNamespace(indexer=_indexer()),
        projected,
        caches,
        positions,
        [None] * len(lengths),
        1,
        current,
    )
    assert shadow is not None
    with pytest.raises(RuntimeError, match="outside its batch"):
        shadow(projected[0:1], caches[0], positions[0])  # no row named
    current["row"] = (1, 7)
    with pytest.raises(RuntimeError, match="outside its batch"):
        shadow(projected[0:1], caches[0], positions[0])  # a row outside the batch
    current["row"] = (1, 0)
    ns = shadow(projected[0:1], caches[0], positions[0])
    assert ns is not None and tuple(ns.selected_blocks.shape) == (1, 1, TOPK)


class _FakeSelAttention:
    """The attention qsa_rows drives: a real indexer (the plan's pass-1 prep runs on it) and the
    projection operands the linears shadow compares against."""

    def __init__(self, indexer):
        self.indexer = indexer
        self.q_proj = object()
        self.k_proj = object()
        self.v_proj = object()


class _FakeSelFwd:
    """The forward object qsa_rows drives: the projections hand back the packed stacks, and
    ``_qsa_attention`` mirrors the real one's select call and verify discard, so the shadow is
    exercised as in production -- including the one-call-per-row the plan's no-double-append
    guarantee rests on."""

    def __init__(self, packed_index, packed_qkv):
        self._packed_index = packed_index
        self._packed_qkv = packed_qkv
        self.shadow_live: list[bool] = []

    def _linear(self, lin, x):
        return self._packed_index

    def _linears(self, lins, x):
        return self._packed_qkv

    def _qsa_attention(self, attention, hidden, cache, position_ids, mask):
        projected = self._linear(attention.indexer.index_qk_proj, hidden)
        assert projected.shape[0] == 1  # the interception handed this row its slice
        self.shadow_live.append("select_from_projected" in vars(attention.indexer))
        selection = attention.indexer.select_from_projected(
            projected, cache, position_ids
        )
        if (
            selection is not None
            and selection.key_len // attention.indexer.compress_ratio
            <= attention.indexer.block_topk
        ):
            selection = None  # the verify discard the real _qsa_attention applies
        return selection


def _qsa_rows_inputs(lengths, width):
    projected, caches, positions, _ = _batch(lengths, width)
    attention = _FakeSelAttention(_indexer())
    fwd = _FakeSelFwd(
        projected,
        tuple(mx.zeros((len(lengths), width, 8), mx.bfloat16) for _ in range(3)),
    )
    mixed = mx.zeros((1, width * len(lengths), 8), mx.bfloat16)
    spans = [(b * width, (b + 1) * width) for b in range(len(lengths))]
    return fwd, attention, mixed, spans, caches, positions


def _qsa_rows_run(lengths, width):
    fwd, attention, mixed, spans, caches, positions = _qsa_rows_inputs(lengths, width)
    out = flashnext.qsa_rows(
        fwd, attention, mixed, spans, caches, positions, [None] * len(positions)
    )
    return out, fwd, attention, caches


def test_qsa_rows_wires_the_shadow_and_tears_it_down(cpu):
    """The eligible batch through qsa_rows: the shadow answers every row (once -- each cache's
    indexer offset advanced by exactly the width, the plan's no-double-append guarantee), the
    dense row's answer is None, the sparse rows' are namespaces, and the shadow is gone after."""
    lengths = [1500, 2600, 3400]
    on_before = flashnext._SEL_ON[0]
    calls_before = engagement.value("qsa.planned.calls")
    out, fwd, attention, caches = _qsa_rows_run(lengths, 1)
    assert flashnext._SEL_ON[0] == on_before + 1
    assert engagement.value("qsa.planned.calls") == calls_before + 1
    assert fwd.shadow_live == [True, True, True]
    assert out[0] is None  # the dense row: planned None, the verify-discard branch
    for ns in out[1:]:
        assert ns is not None and tuple(ns.selected_blocks.shape) == (1, 1, TOPK)
    for c, n in zip(caches, lengths, strict=True):
        # exactly one append per row, from the plan's pass 1 (index_keys' logical
        # length is the append count under either the upstream or the capacity-patched cache)
        assert c.index_keys.shape[1] == n + 1
    assert "select_from_projected" not in vars(attention.indexer)
    assert "_linear" not in fwd.__dict__ and "_linears" not in fwd.__dict__


def test_rows_of_two_widths_are_batched_per_width(cpu, monkeypatch):
    """Widths 2, 4, 2, 4: two batches of two rows, each with the shared projection and the plans, and the
    outputs in row order. (Before, one odd width sent every row back to the per-row flow.)"""
    planned: list = []
    monkeypatch.setattr(
        flashnext,
        "_rows_selection",
        lambda attention, index, caches, positions, masks, width, current: (
            planned.append((list(caches), width))
        ),
    )
    monkeypatch.setattr(flashnext, "_rows_tail", lambda *a: None)

    class Echo:
        def __init__(self):
            self.projected: list = []

        def _linear(self, lin, x):
            self.projected.append(tuple(x.shape))
            return x

        def _linears(self, lins, x):
            return (x, x, x)

        def _qsa_attention(self, attention, hidden, cache, position_ids, mask):
            return hidden * 1

    widths = [2, 4, 2, 4]
    ends = [sum(widths[: i + 1]) for i in range(4)]
    spans = [(e - w, e) for e, w in zip(ends, widths, strict=True)]
    mixed = mx.arange(12 * 8).reshape(1, 12, 8)
    fwd = Echo()
    groups_before = flashnext._C_QSA_WIDTH_GROUPS[0]
    lone_before = flashnext._C_QSA_LONE_ROWS[0]
    out = flashnext.qsa_rows(
        fwd,
        _FakeSelAttention(_indexer()),
        mixed,
        spans,
        list("abcd"),
        [None] * 4,
        [None] * 4,
    )
    assert flashnext._C_QSA_WIDTH_GROUPS[0] == groups_before + 2
    assert flashnext._C_QSA_LONE_ROWS[0] == lone_before
    assert fwd.projected == [(2, 2, 8), (2, 4, 8)]
    assert planned == [(["a", "c"], 2), (["b", "d"], 4)]
    for part, (s, e) in zip(out, spans, strict=True):
        assert mx.array_equal(part, mixed[:, s:e])


def test_a_step_of_two_widths_and_two_rows_is_counted_as_lone_rows(cpu):
    groups, lone = flashnext._C_QSA_WIDTH_GROUPS[0], flashnext._C_QSA_LONE_ROWS[0]
    fwd = SimpleNamespace(_qsa_attention=lambda attention, w, c, p, m: c)
    got = flashnext.qsa_rows(
        fwd,
        None,
        mx.zeros((1, 6, 8)),
        [(0, 2), (2, 6)],
        ["a", "b"],
        [None] * 2,
        [None] * 2,
    )
    assert got == ["a", "b"]
    assert flashnext._C_QSA_WIDTH_GROUPS[0] == groups
    assert flashnext._C_QSA_LONE_ROWS[0] == lone + 2


def test_wide_windows_that_split_into_pairs_share_no_projection(cpu):
    """Past the sparse start a window wider than two is cut into pairs that project themselves."""
    seen: list = []

    class Fwd:
        def _linear(self, lin, x):
            raise AssertionError("a shared projection nobody would read")

        _linears = _linear

        def _qsa_attention(self, attention, hidden, cache, position_ids, mask):
            seen.append(hidden.shape[1])
            return hidden

    _, caches, _, _ = _batch([2600, 3400], 4)
    flashnext.qsa_rows(
        Fwd(),
        _FakeSelAttention(_indexer()),
        mx.zeros((1, 8, 8)),
        [(0, 4), (4, 8)],
        caches,
        [None] * 2,
        [None] * 2,
    )
    assert seen == [4, 4]


def test_qsa_rows_declined_batch_keeps_the_per_row_selection(cpu):
    """An all-dense batch: nothing to score, the plan declines, and every row runs the base
    ``select_from_projected`` (its dense early-return) with no shadow ever installed."""
    lengths = [1500, 1800]
    on_before = flashnext._SEL_OFF[0]
    out, fwd, attention, caches = _qsa_rows_run(lengths, 1)
    assert flashnext._SEL_OFF[0] == on_before + 1
    assert fwd.shadow_live == [False, False]
    assert out == [None, None]
    for c, n in zip(caches, lengths, strict=True):
        assert c.index_keys.shape[1] == n + 1
    assert "select_from_projected" not in vars(attention.indexer)


def test_qsa_rows_removes_the_shadow_when_a_row_raises(cpu):
    """A row that fails leaves no shadow behind (the finally's ``del``, as for the projections)."""

    def boom(self, attention, hidden, cache, position_ids, mask):
        raise RuntimeError("row failed")

    fwd, attention, mixed, spans, caches, positions = _qsa_rows_inputs([2600, 3400], 1)
    original = _FakeSelFwd._qsa_attention
    _FakeSelFwd._qsa_attention = boom
    try:
        with pytest.raises(RuntimeError, match="row failed"):
            flashnext.qsa_rows(
                fwd, attention, mixed, spans, caches, positions, [None] * len(positions)
            )
    finally:
        _FakeSelFwd._qsa_attention = original
    assert "select_from_projected" not in vars(attention.indexer)
    assert "_linear" not in fwd.__dict__ and "_linears" not in fwd.__dict__


def test_metal_zeros_plan_matches_the_per_row_flow(on_metal):
    """The plan's picks on Metal, real kernels: the all-zero projected makes every score exactly
    zero in both arms (the batched kernel's bf16 accumulation and the fp32 matmul both give
    zero), so the tie-break decides both and the picks are exact."""
    for width in (1, 2):
        lengths = [1500, 2600, 3400]
        projected, _, _, keys = _batch(lengths, width)
        indexer, base_sels, base_caches = _base_arm(lengths, width, keys, projected)
        plan_sels, plan_caches = _plan_arm(lengths, width, keys, projected, indexer)
        assert plan_sels[0] is None
        _assert_same(base_sels, plan_sels, base_caches, plan_caches)


# ── the batched attention launch (SPEC-27 lever e2): qsa_rows' planned batches route their
# sparse rows through qsa_attn_slots.attend_slots -- the orchestration on CPU with the kernel
# stubbed; the kernel's bits are test_qsa_attn_slots' gate ──────────────────────────────

from yunshu_engine.arch.qwen4.kernels import qsa_attn_slots as attn_slots  # noqa: E402
from yunshu_engine.arch.qwen4.kernels import qsa_decode_strided as qds  # noqa: E402
from yunshu_engine.arch.qwen4.kernels.qsa_index_capacity import SegmentedKV  # noqa: E402

AH, AKV, AD = (
    4,
    2,
    64,
)  # the fake attention's shapes (d_size % 32 == 0, q_heads % kv_heads == 0)


class _FakeSlotsAttention(_FakeSelAttention):
    """The selection attention plus what the batched attend reads: the head shapes, the scale,
    the output projection, and a ``_prepare_projected_qkv`` that records the shadow's liveness
    and hands back production-shaped artifacts (a segmented K/V, a gate)."""

    def __init__(self, indexer):
        super().__init__(indexer)
        self.o_proj = object()
        self.num_attention_heads = AH
        self.num_key_value_heads = AKV
        self.head_dim = AD
        self.scale = AD**-0.5
        self.prep_calls: list = []

    def _prepare_projected_qkv(
        self, q_proj, keys, values, cache, position_ids, pe, mask
    ):
        self.prep_calls.append(
            ("select_from_projected" in vars(self.indexer), cache.tag)
        )
        w = int(q_proj.shape[1])
        queries = mx.zeros((1, AH, w, AD), mx.bfloat16)
        seg = SegmentedKV(
            mx.zeros((1, AKV, 5, AD), mx.bfloat16),
            mx.zeros((1, AKV, 3, AD), mx.bfloat16),
        )
        return queries, seg, seg, mx.zeros((1, w, AH * AD), mx.bfloat16), None


class _FakeSlotsFwd(_FakeSelFwd):
    """The forward object: the index projection hands back the packed stack, anything else (the
    epilogue's output projection) comes back marked, and ``_qsa_attention`` mirrors the base
    flow's classify-then-either-way shape so a dense row's answer is identifiable."""

    def __init__(self, packed_index, packed_qkv, index_proj):
        super().__init__(packed_index, packed_qkv)
        self._index_proj = index_proj

    def _linear(self, lin, x):
        if lin is self._index_proj:
            return self._packed_index
        return ("o_proj", tuple(x.shape))

    def _qsa_attention(self, attention, hidden, cache, position_ids, mask):
        projected = self._linear(attention.indexer.index_qk_proj, hidden)
        assert projected.shape[0] == 1
        self.shadow_live.append("select_from_projected" in vars(attention.indexer))
        selection = attention.indexer.select_from_projected(
            projected, cache, position_ids
        )
        if (
            selection is None
            or selection.key_len // attention.indexer.compress_ratio
            <= attention.indexer.block_topk
        ):
            return ("dense", cache.tag)
        return ("base-sparse", cache.tag)


def _slots_inputs(lengths, width=1):
    projected, caches, positions, _ = _batch(lengths, width)
    for b, c in enumerate(caches):
        c.tag = b
    indexer = _indexer()
    attention = _FakeSlotsAttention(indexer)
    fwd = _FakeSlotsFwd(
        projected,
        tuple(mx.zeros((len(lengths), width, 8), mx.bfloat16) for _ in range(3)),
        indexer.index_qk_proj,
    )
    mixed = mx.zeros((1, width * len(lengths), 8), mx.bfloat16)
    spans = [(b * width, (b + 1) * width) for b in range(len(lengths))]
    return fwd, attention, mixed, spans, caches, positions, indexer


def _run_slots(fwd, attention, mixed, spans, caches, positions, monkeypatch):
    """qsa_rows with the device gates stubbed (the CPU orchestration cannot pass a Metal gate;
    test_qsa_attn_slots.py runs the real one) and the batched attend captured."""
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    captured = {}

    def stub_attend(
        queries, keys, values, block_indices, query_ends, *, scale, block_size
    ):
        captured["attend"] = (
            queries,
            keys,
            values,
            block_indices,
            query_ends,
            scale,
            block_size,
        )
        return mx.zeros(
            (queries.shape[0], queries.shape[1], queries.shape[2], queries.shape[3]),
            queries.dtype,
        )

    dispatched = []

    def stub_dispatch(queries, keys, values, block_indices, query_ends, **kwargs):
        dispatched.append((queries.shape, keys, block_indices.shape))
        return mx.zeros((1, AH, queries.shape[2], AD), queries.dtype)

    monkeypatch.setattr(attn_slots, "attend_slots", stub_attend)
    monkeypatch.setattr(qds, "dispatch_qsa_attention", stub_dispatch)
    out = flashnext.qsa_rows(
        fwd, attention, mixed, spans, caches, positions, [None] * len(positions)
    )
    return out, captured, dispatched


def test_qsa_rows_slots_batch_the_sparse_rows(cpu, monkeypatch):
    """The planned batch: the dense row keeps the base flow, the sparse rows attend in one
    stubbed launch (their stacked queries, picks and ends as the kernel takes them), each row's
    epilogue is the base flow's two lines, every cache appended exactly once, and the shadows are
    gone after."""
    lengths = [1500, 2600, 3400]
    on_before = flashnext._SLOTS_ON[0]
    off_before = flashnext._SLOTS_OFF[0]
    fwd, attention, mixed, spans, caches, positions, _ = _slots_inputs(lengths)
    out, captured, dispatched = _run_slots(
        fwd, attention, mixed, spans, caches, positions, monkeypatch
    )
    assert flashnext._SLOTS_ON[0] == on_before + 1
    assert flashnext._SLOTS_OFF[0] == off_before
    assert dispatched == []  # the kernel path took every sparse row
    queries, keys, values, bi, qe, scale, block_size = captured["attend"]
    assert tuple(queries.shape) == (2, AH, 1, AD)  # the two sparse rows, stacked
    assert len(keys) == len(values) == 2
    assert all(isinstance(k, SegmentedKV) for k in keys)
    assert tuple(bi.shape) == (2, TOPK) and tuple(qe.shape) == (2,)
    assert block_size == RATIO
    assert out[0] == ("dense", 0)  # the dense row: the base flow, untouched
    assert out[1] == ("o_proj", (1, 1, AH * AD)) and out[2] == (
        "o_proj",
        (1, 1, AH * AD),
    )
    # the prep ran once per sparse row with the select shadow live, and no append ran twice
    assert [t for (_, t) in attention.prep_calls] == [1, 2]
    assert all(live for (live, _) in attention.prep_calls)
    for c, n in zip(caches, lengths, strict=True):
        assert c.index_keys.shape[1] == n + 1
    assert "select_from_projected" not in vars(attention.indexer)
    assert "_linear" not in fwd.__dict__ and "_linears" not in fwd.__dict__


def test_qsa_rows_slots_kernel_decline_falls_back_to_the_per_row_dispatch(
    cpu, monkeypatch
):
    """A batch the kernel declines: every collected row runs the per-row dispatch on its own
    collected artifacts -- the prep never re-runs."""
    lengths = [2600, 3400]
    fwd, attention, mixed, spans, caches, positions, _ = _slots_inputs(lengths)
    off_before = flashnext._SLOTS_OFF[0]

    def decline(*a, **k):
        return None

    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(attn_slots, "attend_slots", decline)
    dispatched = []

    def stub_dispatch(queries, keys, values, block_indices, query_ends, **kwargs):
        dispatched.append((tuple(queries.shape), tuple(block_indices.shape)))
        return mx.zeros((1, AH, queries.shape[2], AD), queries.dtype)

    monkeypatch.setattr(qds, "dispatch_qsa_attention", stub_dispatch)
    out = flashnext.qsa_rows(
        fwd, attention, mixed, spans, caches, positions, [None] * len(positions)
    )
    assert flashnext._SLOTS_OFF[0] == off_before  # the gate passed; the KERNEL declined
    assert dispatched == [((1, AH, 1, AD), (1, 1, TOPK))] * 2
    assert out[0] == ("o_proj", (1, 1, AH * AD)) and out[1] == (
        "o_proj",
        (1, 1, AH * AD),
    )
    assert [t for (_, t) in attention.prep_calls] == [0, 1]


def test_qsa_rows_slots_gate_decline_keeps_the_per_row_flow(cpu, monkeypatch):
    """A batch the gate declines (heads that do not divide): every row keeps the base
    ``_qsa_attention``, no attend is built, and the shadow still classifies nothing."""
    lengths = [2600, 3400]
    fwd, attention, mixed, spans, caches, positions, _ = _slots_inputs(lengths)
    attention.num_key_value_heads = 3  # AH % 3 != 0
    on_before = flashnext._SLOTS_ON[0]
    off_before = flashnext._SLOTS_OFF[0]
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)

    def never(*a, **k):
        raise AssertionError("the declined batch must not build a batched attend")

    monkeypatch.setattr(attn_slots, "attend_slots", never)
    out = flashnext.qsa_rows(
        fwd, attention, mixed, spans, caches, positions, [None] * len(positions)
    )
    assert flashnext._SLOTS_OFF[0] == off_before + 1
    assert flashnext._SLOTS_ON[0] == on_before
    assert out == [("base-sparse", 0), ("base-sparse", 1)]
    assert attention.prep_calls == []  # the inline sparse flow never ran
    # the rows went through the base _qsa_attention, whose select calls the shadow answered
    assert fwd.shadow_live == [True, True]
    for c, n in zip(caches, lengths, strict=True):
        assert c.index_keys.shape[1] == n + 1  # the plan's pass 1 appended once
    assert "select_from_projected" not in vars(attention.indexer)
