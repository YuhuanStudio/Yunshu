"""Parity contracts of the fused Qwen4 MoE prefill (SPEC-45 L033).

The kernels are derived from Rapid-MLX (rapid_mlx/kernels/qwen4_moe_prefill.py @ ebfc1dcc and
moe_grouped_gemm.py @ 270ea4bf, both Apache-2.0). Three claims are pinned here, each against the
arithmetic the current path computes:

- the counting sort groups the routes exactly like an argsort would (deterministic part only:
  within one expert the atomic cursor order is not fixed);
- ``fused_combine`` equals ``(y[inv] * scores).sum(-2) + mx.sigmoid(glog) * shared`` bit for bit
  (the sequential-T accumulation and the sigmoid mirror of the MLX 0.32.5 elementwise form);
- the grouped GEMM equals ``mx.gather_qmm(..., sorted_indices=True)`` bit for bit (the upstream
  probe, re-measured at the served geometry per pair), and the full block path against the stock
  ``Qwen3_5MoeSparseMoeBlock.__call__`` — the served prefill's own arithmetic, which sorts at
  every admitted size — is asserted bit-identical on admitted hardware above ``MIN_ROUTES``.
  The floor is measured, not guessed: at m <= 768 routes gather_qmm's sorted kernel changes
  reduction strategy and the two diverge by a few ulps (real checkpoint weights, two activation
  scales, 2026-12-15), so a prompt's small tail segment declines (``few_routes``) and keeps the
  stock arithmetic. The forwarder's unsorted gather is a different rounding class on this device
  (measured 2026-12-15: max abs 8 at synthetic O(450) magnitudes); no served prefill path takes
  it, and the identity test records the class.

The admission and decline matrix runs everywhere (CPU). The Metal kernels run on the M3 (the
counting sort and the combine are generation-independent); the grouped GEMM, the gather identities
and the full-block parity skip on hardware the admission declines (``device_caps``), so the M3
suite exercises the decline and the M5 Max station exercises the engaged path.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine import engagement, module_cache
from yunshu_engine.arch.qwen4.kernels import qwen4_moe_prefill as pf
from yunshu_engine.kernels import gpu_probe, moe_prefill
from yunshu_engine.kernels import moe_grouped_gemm as grouped

metal = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal required")


def _proj(e=2, n=64, k=64):
    w, s, b = mx.quantize(
        mx.sin(mx.arange(e * n * k).reshape(e, n, k)).astype(mx.bfloat16), 64, 4
    )
    return SimpleNamespace(
        weight=w,
        scales=s,
        biases=b,
        mode="affine",
        bits=4,
        group_size=64,
        bias=None,
    )


def _block(e=8, k=4, hidden=64, inter=64):
    block = SimpleNamespace(
        training=False,
        top_k=k,
        num_experts=e,
        switch_mlp=SimpleNamespace(
            arena=None,
            up_proj=_proj(e, inter, hidden),
            gate_proj=_proj(e, inter, hidden),
            down_proj=_proj(e, hidden, inter),
            activation=lambda up, gate: up * gate,
        ),
    )
    module_cache.put(
        block.switch_mlp, "_yunshu_grouped_prefill", True
    )  # passed the load self-test
    return block


@pytest.fixture
def caps_ok(monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(gpu_probe, "caps", lambda: SimpleNamespace(nax_qualified=True))
    monkeypatch.setitem(grouped._PROBED, "affine", True)


# ── admission / decline matrix (CPU) ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "case,reason",
    [
        ("ok", None),
        ("training", "training"),
        ("no_metal", "no_metal"),
        ("decode", "decode_or_rank"),
        ("rank", "decode_or_rank"),
        ("window", "short_window"),
        ("width", "dims"),
        ("k0", "dims"),
        ("k17", "dims"),
        ("e0", "dims"),
        ("e257", "dims"),
        ("small", "dims"),
        ("tails", "few_routes"),
        ("arena", "switch_layout"),
        ("layout", "switch_layout"),
        ("caps", "device_caps"),
        ("fp16", "dtype"),
        ("quant", "quant"),
        ("bias", "bias"),
        ("w_none", "weights"),
        ("b_none", "weights"),
        ("probe", "probe_failed"),
    ],
)
def test_prefill_decline_matrix(monkeypatch, case, reason):
    monkeypatch.setattr(mx.metal, "is_available", lambda: case != "no_metal")
    monkeypatch.setattr(
        gpu_probe,
        "caps",
        lambda: SimpleNamespace(nax_qualified=case != "caps"),
    )
    monkeypatch.setitem(grouped._PROBED, "affine", case != "probe")
    block = _block()
    # the default clears every count rule: m = 1*512*4 = 2048 = MIN_ROUTES
    x = mx.zeros((1, 512, 64), mx.bfloat16)
    if case == "training":
        block.training = True
    elif case == "decode":
        x = mx.zeros((1, 1, 64), mx.bfloat16)
    elif case == "rank":
        x = mx.zeros((16, 64), mx.bfloat16)
    elif case == "window":
        x = mx.zeros((1, 8, 64), mx.bfloat16)
    elif case == "width":
        x = mx.zeros((1, 512, 65), mx.bfloat16)
    elif case == "small":
        x = mx.zeros((1, 12, 64), mx.bfloat16)  # past the window, m = 48 < 64
    elif case == "tails":
        x = mx.zeros((1, 128, 64), mx.bfloat16)  # past the window, m = 512 < 2048
    elif case == "k0":
        block.top_k = 0
    elif case == "k17":
        block.top_k = 17
    elif case == "e0":
        block.num_experts = 0
    elif case == "e257":
        block.num_experts = 257
    elif case == "arena":
        block.switch_mlp.arena = object()
    elif case == "layout":
        del block.switch_mlp.up_proj
    elif case == "fp16":
        x = x.astype(mx.float16)
    elif case == "quant":
        block.switch_mlp.up_proj.mode = "mxfp4"
    elif case == "bias":
        block.switch_mlp.up_proj.bias = mx.zeros((2, 64))
    elif case == "w_none":
        block.switch_mlp.up_proj.weight = None
    elif case == "b_none":
        block.switch_mlp.down_proj.biases = None
    assert pf.prefill_decline_reason(block, x) == reason


def test_prefill_decline_checks_projections_in_order(caps_ok):
    # every routed projection must be admitted; the down projection's own rules apply to it
    block = _block()
    block.switch_mlp.down_proj.group_size = 32
    assert (
        pf.prefill_decline_reason(block, mx.zeros((1, 512, 64), mx.bfloat16)) == "quant"
    )


def test_grouped_decline_matrix(monkeypatch):
    monkeypatch.setattr(gpu_probe, "caps", lambda: SimpleNamespace(nax_qualified=True))
    monkeypatch.setitem(grouped._PROBED, "affine", True)
    p = _proj()
    assert grouped.decline_reason(p, mx.bfloat16, 2, 16, probe=False) is None
    assert grouped.decline_reason(p, mx.float16, 2, 16, probe=False) == "dtype"
    assert grouped.decline_reason(p, mx.bfloat16, 2, 15, probe=False) == "dims"
    assert grouped.decline_reason(p, mx.bfloat16, 0, 16, probe=False) == "dims"
    q = _proj()
    q.weight = mx.zeros((2, 63, 8), mx.uint32)
    assert grouped.decline_reason(q, mx.bfloat16, 2, 16, probe=False) == "dims"
    r = _proj()
    r.scales = r.scales.astype(mx.float32)
    assert grouped.decline_reason(r, mx.bfloat16, 2, 16, probe=False) == "dtype"
    s = _proj()
    s.bias = mx.zeros((2, 64))
    assert grouped.decline_reason(s, mx.bfloat16, 2, 16, probe=False) == "bias"
    assert grouped.decline_reason(p, mx.bfloat16, 2, 16, probe=True) is None


def test_grouped_caps_gate(monkeypatch):
    monkeypatch.setattr(gpu_probe, "caps", lambda: SimpleNamespace(nax_qualified=False))
    assert (
        grouped.decline_reason(_proj(), mx.bfloat16, 2, 16, probe=False)
        == "device_caps"
    )


def test_decode_and_short_window_decline_before_any_compute(caps_ok):
    # the fused path never sees a decode row or the stock exact-affine decode-block window: both
    # decline before the grouped admission, so those shapes keep the stock arithmetic on every
    # device (the installed block call routes declines to the original stock call verbatim)
    block = _block()
    assert (
        pf.prefill_decline_reason(block, mx.zeros((1, 1, 64), mx.bfloat16))
        == "decode_or_rank"
    )
    assert (
        pf.prefill_decline_reason(block, mx.zeros((1, 8, 64), mx.bfloat16))
        == "short_window"
    )
    assert (
        pf.prefill_decline_reason(block, mx.zeros((2, 8, 64), mx.bfloat16))
        == "short_window"
    )


# ── counting sort and fused combine (Metal, generation-independent) ────────────────────────────


@pytest.mark.parametrize("length,e,k", [(13, 1, 8), (63, 37, 16), (137, 256, 8)])
@pytest.mark.parametrize("dtype", [mx.int32, mx.uint32])
@pytest.mark.parametrize("hotspot", [False, True])
@metal
def test_counting_sort_groups_like_argsort(length, e, k, dtype, hotspot):
    idx = mx.random.randint(0, max(1, e - 3), (2, length, k)).astype(dtype)
    idx[..., 1] = idx[..., 0]  # duplicate experts within tokens; leave empty experts
    if hotspot:
        idx = mx.full(idx.shape, e - 1, dtype)
    flat = idx.flatten().astype(mx.uint32)
    tok, ids, inv, offsets = moe_prefill._counting_sort_perm(idx, e)
    assert ids.shape == (flat.size,) and inv.shape == (flat.size,)
    assert mx.array_equal(ids, mx.sort(flat)).item()
    assert mx.array_equal(mx.sort(inv), mx.arange(flat.size, dtype=mx.uint32)).item()
    assert mx.array_equal(ids[inv], flat).item()
    # the offsets tile the sorted runs: expert e's rows are contiguous at [offsets[e], offsets[e+1])
    counts = mx.sum(flat == mx.arange(e, dtype=mx.uint32)[:, None], axis=1).astype(
        mx.uint32
    )
    want = mx.concatenate([mx.zeros(1, mx.uint32), mx.cumsum(counts)])
    assert mx.array_equal(offsets, want).item()
    assert mx.array_equal(offsets[e], mx.array(flat.size, mx.uint32)).item()
    assert tok.shape == (flat.size,) and mx.max(tok).item() < 2 * length


@metal
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("h", [64, 256, 2048])
@pytest.mark.parametrize("zero_shared", [False, True])
def test_fused_combine_matches_the_elementwise_form_bit_for_bit(dtype, h, zero_shared):
    x = mx.random.normal((2, 63, h)).astype(dtype)
    idx = mx.zeros((2, 63, 8), mx.uint32)  # all routes duplicate the same expert
    _, _, inv, _ = moe_prefill._counting_sort_perm(idx, 256)
    y = mx.random.normal((idx.size, 1, h)).astype(dtype)
    scores = mx.random.uniform(shape=idx.shape).astype(dtype)
    scores[:, ::3] = 0
    shared = mx.zeros_like(x) if zero_shared else x
    glog = mx.random.normal((2, 63, 1)).astype(dtype) * 5
    glog[0, :3, 0] = mx.array([-20, 0, 20], dtype)
    routed = (y[inv].reshape(2, 63, 8, h) * scores[..., None]).sum(axis=-2)
    want = routed + mx.sigmoid(glog) * shared
    got = pf.fused_combine(y, inv, scores, shared, glog)
    assert mx.array_equal(got, want).item()


# ── the grouped GEMM and the gather identity (Metal, admitted hardware only) ───────────────────


def _admitted(proj, m):
    reason = grouped.decline_reason(proj, mx.bfloat16, 4, m, probe=False)
    if reason is not None:
        pytest.skip(reason)
    assert grouped._probed()  # on admitted hardware a broken kernel must fail, not skip


@metal
@pytest.mark.parametrize(
    "counts", [[16] * 4, [97, 17, 5, 1], [0, 8, 0, 8], [65, 129, 0, 1]]
)
@pytest.mark.parametrize("row_map", [False, True])
def test_grouped_gemm_is_bit_exact_vs_sorted_gather(counts, row_map):
    p = _proj(4, 128, 128)
    _admitted(p, sum(counts))
    ids = mx.array([e for e, c in enumerate(counts) for _ in range(c)], mx.uint32)
    offs = mx.concatenate(
        [mx.zeros(1, mx.uint32), mx.cumsum(mx.array(counts, mx.uint32))]
    )
    tok = mx.arange(ids.size, dtype=mx.uint32) % 13
    x = mx.sin(mx.arange(13 * 128).reshape(13, 128)).astype(mx.bfloat16)
    act = grouped.moe_grouped_gemm(
        x if row_map else x[tok], p, offs, ids.size, tok_idx=tok if row_map else None
    )
    assert act is not None
    ref = mx.gather_qmm(
        x[tok, None, :],
        p.weight,
        p.scales,
        p.biases,
        rhs_indices=ids,
        transpose=True,
        group_size=64,
        bits=4,
        mode="affine",
        sorted_indices=True,
    ).reshape(ids.size, 128)
    assert mx.array_equal(act.view(mx.uint8), ref.view(mx.uint8)).item()


@metal
@pytest.mark.parametrize(
    "e,n,k,tokens,top_k", [(256, 512, 2048, 512, 8), (256, 2048, 512, 512, 8)]
)
def test_gather_identities_at_the_served_geometry(e, n, k, tokens, top_k):
    """Two identities at the served checkpoint's geometry (Qwen4-35B-A3B's gate/up and down
    triples, 512-token chunks, top_k 8, random packed weights), measured on the M5 Max station
    2026-12-15:

    - the port's claim: the grouped GEMM over the counting-sort row map reproduces the SORTED
      ``gather_qmm`` bit for bit, per pair (within-expert row order comes from an atomic cursor,
      so the comparison indexes by pair, not row). The served prefill's stock block sorts at
      every admitted size, so this is the identity the fused path rides on;
    - the record: the sorted and UNsorted gathers are NOT bit-identical on this device (max abs
      8 at the test's O(450) magnitudes) but stay a small fraction of the signal — the rounding
      class the forwarder's unsorted gather would ride on if a served path ever took it. No
      served prefill path does (block-level admission sorts), so this only pins the class.

    It binds only where the port engages (admitted hardware): elsewhere the fused path declines
    and neither identity matters in production, so the test skips."""
    if not gpu_probe.caps().nax_qualified:
        pytest.skip("gather identities only bind where the port engages")
    pairs = tokens * top_k
    w = mx.random.randint(0, 65536, (e, n, k // 8), dtype=mx.uint32)
    s = mx.random.normal((e, n, k // 64)).astype(mx.bfloat16)
    b = mx.random.normal((e, n, k // 64)).astype(mx.bfloat16)
    proj = SimpleNamespace(
        weight=w, scales=s, biases=b, mode="affine", bits=4, group_size=64, bias=None
    )
    reason = grouped.decline_reason(proj, mx.bfloat16, e, pairs, probe=False)
    if reason is not None:
        pytest.skip(reason)
    assert grouped._probed()  # on admitted hardware a broken kernel must fail, not skip
    x = mx.random.normal((tokens, k)).astype(mx.bfloat16)
    idx = mx.random.randint(0, e, (tokens, top_k)).astype(mx.uint32)
    flat = idx.flatten()
    x4 = mx.expand_dims(x, (-2, -3))
    unsorted = mx.gather_qmm(
        x4,
        w,
        s,
        b,
        rhs_indices=idx,
        transpose=True,
        group_size=64,
        bits=4,
        mode="affine",
        sorted_indices=False,
    ).reshape(tokens, top_k, n)
    order = mx.argsort(flat)
    inv = mx.argsort(order)
    x_s = mx.expand_dims(x[order // top_k], (-2, -3))
    sorted_out = mx.gather_qmm(
        x_s,
        w,
        s,
        b,
        rhs_indices=flat[order].reshape(pairs, 1),
        transpose=True,
        group_size=64,
        bits=4,
        mode="affine",
        sorted_indices=True,
    ).reshape(pairs, n)
    unsorted_pairs = unsorted.reshape(pairs, n)
    exact = mx.array_equal(unsorted_pairs, sorted_out[inv]).item()
    a = unsorted_pairs.astype(mx.float32)
    b32 = sorted_out[inv].astype(mx.float32)
    abs_diff = mx.max(mx.abs(a - b32)).item()
    rel = abs_diff / max(mx.max(mx.abs(b32)).item(), 1e-9)
    print(
        f"sorted-vs-unsorted gather (E={e} n={n} k={k}): exact={exact} "
        f"max_abs={abs_diff:.6g} rel_to_signal={rel:.3g}"
    )
    assert rel <= 0.05, (
        f"sorted gather diverges from unsorted beyond the rounding class "
        f"(max_abs {abs_diff:.6g}, rel_to_signal {rel:.3g})"
    )
    # the port's identity, per pair: counting-sort row map + grouped GEMM == sorted gather
    tok_c, _ids_c, inv_c, offsets = moe_prefill._counting_sort_perm(idx, e)
    g_out = grouped.moe_grouped_gemm(x, proj, offsets, pairs, tok_idx=tok_c)
    assert g_out is not None
    assert mx.array_equal(g_out[inv_c], sorted_out[inv]).item(), (
        f"grouped GEMM diverges from the sorted gather at the served geometry (E={e} n={n} k={k})"
    )


# ── the installed block call (the served seam) ─────────────────────────────────────────────────


_MISSING = object()


@pytest.fixture
def installed():
    """``pf.install()`` with a full restore: the patched ``Qwen4ExpSparseMoeBlock.__call__`` and
    the module state go back exactly as they were, so the suite is order-independent."""
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock

    saved_call = Qwen4ExpSparseMoeBlock.__dict__.get("__call__", _MISSING)
    saved_state = dict(pf._STATE)
    assert pf.install()
    yield Qwen4ExpSparseMoeBlock
    if saved_call is _MISSING:
        if "__call__" in Qwen4ExpSparseMoeBlock.__dict__:
            delattr(Qwen4ExpSparseMoeBlock, "__call__")
    else:
        Qwen4ExpSparseMoeBlock.__call__ = saved_call
    pf._STATE.clear()
    pf._STATE.update(saved_state)


def test_install_is_idempotent_and_restores(installed):
    # a second install is a no-op (the state guard), and the fixture restores the class attribute
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock

    patched = Qwen4ExpSparseMoeBlock.__call__
    assert pf.install() is True
    assert Qwen4ExpSparseMoeBlock.__call__ is patched
    assert pf._STATE["installed"] is True and pf._STATE["glog"] is not None
    assert pf._STATE["original"] is not None


# ── the full block path (Metal, admitted hardware only) ────────────────────────────────────────


def _real_block():
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock

    args = SimpleNamespace(
        hidden_size=64,
        num_experts=8,
        num_experts_per_tok=4,
        norm_topk_prob=True,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    block = Qwen4ExpSparseMoeBlock(args)
    block.set_dtype(mx.bfloat16)
    block.eval()
    mlp = block.switch_mlp
    for name in ("up_proj", "gate_proj", "down_proj"):
        setattr(mlp, name, getattr(mlp, name).to_quantized(64, 4, "affine"))
    return block


@metal
def test_full_block_path_is_bit_identical_to_the_stock_call(installed):
    """The served seam, end to end: a real ``Qwen4ExpSparseMoeBlock`` (quantized affine q4 g64
    switch projections, bf16) called through the installed class — the same ``self.mlp(mixed)``
    the raw model loop makes — against the stock block's own ``__call__`` (the parent class,
    unbound, so the patch cannot taint the reference). The stock sorts at every admitted size
    and the grouped GEMM is bit-identical to the sorted gather above ``MIN_ROUTES``, so
    the fused path must reproduce the stock output bit for bit; any diff fails closed with the
    measured magnitude. x clears the route floor: m = 2*256*4 = 2048."""
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock

    block = _real_block()
    x = (mx.random.normal((2, 256, 64)) * 0.1).astype(mx.bfloat16)
    refused = moe_prefill.certify(block.switch_mlp)
    assert (
        refused != "self_test_differs"
    )  # on admitted hardware a difference is a failure, not a skip
    reason = refused or pf.prefill_decline_reason(block, x)
    if reason is not None:
        pytest.skip(reason)
    ref = Qwen3_5MoeSparseMoeBlock.__call__(block, x)
    mx.eval(ref)
    before = engagement.snapshot().get("moe_prefill_grouped", {}).get("count", 0)
    got = block(x)
    mx.eval(got)
    after = engagement.snapshot().get("moe_prefill_grouped", {}).get("count", 0)
    assert (
        after == before + 1
    )  # the patched call engaged the fused path, not the stock fallback
    assert got.shape == ref.shape and got.dtype == ref.dtype
    exact = mx.array_equal(got, ref).item()
    if not exact:
        a = got.astype(mx.float32)
        b = ref.astype(mx.float32)
        abs_diff = mx.max(mx.abs(a - b)).item()
        rel = abs_diff / max(mx.max(mx.abs(b)).item(), 1e-9)
        pytest.fail(
            f"fused block path is not bit-identical to the stock call "
            f"(max_abs {abs_diff:.6g}, rel_to_signal {rel:.3g})"
        )


def test_served_checkpoint_geometry_is_admitted(monkeypatch):
    """The static admission must pass the served checkpoint's stored layout: Qwen4-35B-A3B-oQ4e-mtp
    keeps the routed experts as U32-packed affine q4 group 64 with BF16 scales/biases — gate/up
    (256, 512, 2048) and down (256, 2048, 512). A quant or layout drift fails here, not in
    production. The hardware gate is stubbed (this is the static rule test, on any device) and the
    probe is excluded."""
    monkeypatch.setattr(gpu_probe, "caps", lambda: SimpleNamespace(nax_qualified=True))

    def served(n: int, k: int, e: int = 256):
        return SimpleNamespace(
            weight=mx.zeros((e, n, k // 8), mx.uint32),
            scales=mx.zeros((e, n, k // 64), mx.bfloat16),
            biases=mx.zeros((e, n, k // 64), mx.bfloat16),
            mode="affine",
            bits=4,
            group_size=64,
            bias=None,
        )

    # a 512-token chunk at top_k 8: 4096 routes
    assert (
        grouped.decline_reason(served(512, 2048), mx.bfloat16, 256, 4096, probe=False)
        is None
    )
    assert (
        grouped.decline_reason(served(2048, 512), mx.bfloat16, 256, 4096, probe=False)
        is None
    )
