"""A decoder layer run once over R stacked decode rows (``kernels.layer_rows``) gives every row its own one-row result.

CPU float32, the real Gemma-4 attention class bound as ``staged_gqa`` inside a toy layer with the model's call convention
``(x, mask, cache, per_layer_input, shared_kv, offset) -> (x, shared_kv, offset)``. The bit identity on the GPU kernels is
checked by scripts/research/generic_rows_step_probe.py --check; here: structure, per-row caches, the shared-KV hand-off."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_vlm")
pytest.importorskip("greenlet")

from mlx_lm.models.cache import KVCache  # noqa: E402

from yunshu_engine.blocks import registry  # noqa: E402
from yunshu_engine.blocks.native import BlockedAttention  # noqa: E402
from yunshu_engine.blocks.rows import Rows  # noqa: E402
from yunshu_engine.kernels import layer_rows, row_lockstep  # noqa: E402

D, H, HKV, HD, P = 32, 4, 2, 16, 8


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _attention(idx: int, shared: bool):
    from mlx_vlm.models.gemma4.language import Attention

    cfg = SimpleNamespace(
        layer_types=["full_attention"] * 4, global_head_dim=HD, head_dim=HD, hidden_size=D, num_attention_heads=H, attention_k_eq_v=False,
        num_global_key_value_heads=HKV, per_layer_config=None, num_key_value_heads=HKV, rms_norm_eps=1e-6, rope_traditional=False,
        rope_parameters={"full_attention": {"rope_theta": 1e4, "rope_type": "default"}}, max_position_embeddings=512, num_hidden_layers=4,
        num_kv_shared_layers=2,
    )  # fmt: skip
    return Attention(cfg, idx, kv_shared_only=shared)


class Layer(nn.Module):
    def __init__(self, idx: int, shared: bool):
        super().__init__()
        attn = _attention(idx, shared)
        kind = "kv_shared_attention" if shared else "staged_gqa"
        cfg = {"num_kv_shared_layers": 2}
        block = registry.bind("attention", kind, attn, cfg, idx)
        self.self_attn = BlockedAttention(
            attn, SimpleNamespace(attention=lambda i: block), idx
        )
        self.input_layernorm = nn.RMSNorm(D)
        self.mlp_up = nn.Linear(D, 2 * D, bias=False)
        self.mlp_down = nn.Linear(2 * D, D, bias=False)
        self.gate = nn.Linear(D, P, bias=False)
        self.proj = nn.Linear(P, D, bias=False)

    def __call__(
        self,
        x,
        mask=None,
        cache=None,
        per_layer_input=None,
        shared_kv=None,
        offset=None,
    ):
        h = self.input_layernorm(x)
        h, shared_kv, offset = self.self_attn(
            h, mask, cache, shared_kv=shared_kv, offset=offset
        )
        x = x + h
        x = x + self.mlp_down(nn.gelu_approx(self.mlp_up(x)))
        x = x + self.proj(nn.gelu_approx(self.gate(x)) * per_layer_input)
        return x, shared_kv, offset


def _rows(layer, n_rows, history):
    caches, xs, plis = [], [], []
    for r in range(n_rows):
        c = KVCache()
        p = mx.random.normal((1, history[r], D), key=mx.random.key(10 + r))
        layer.self_attn._wrapped(p, "causal", c)
        caches.append(c)
        xs.append(mx.random.normal((1, 1, D), key=mx.random.key(20 + r)))
        plis.append(mx.random.normal((1, 1, P), key=mx.random.key(30 + r)))
    return caches, xs, plis


def _copy(c: KVCache) -> KVCache:
    n = KVCache()
    n.keys, n.values, n.offset = mx.array(c.keys), mx.array(c.values), c.offset
    return n


def _close(a, b):
    return float(mx.max(mx.abs(a - b)).item()) <= 1e-5


def test_the_stacked_layer_gives_each_row_its_own_result_and_cache():
    mx.random.seed(0)
    layer = Layer(0, False)
    caches, xs, plis = _rows(layer, 3, [5, 9, 2])
    own_caches = [_copy(c) for c in caches]
    want = [
        layer(x, None, c, per_layer_input=p)
        for x, c, p in zip(xs, own_caches, plis, strict=True)
    ]
    layer_rows._swap(layer)
    try:
        calls = []
        for x, c, p in zip(xs, caches, plis, strict=True):
            sig = layer_rows.call_signature(layer, (x, None, c), {"per_layer_input": p})
            assert not isinstance(sig, str), sig
            calls.append(sig)
        got = layer_rows.run_part(layer, calls)
    finally:
        layer_rows.uninstall()
    for (wx, wkv, woff), (gx, gkv, goff), c, oc in zip(
        want, got, caches, own_caches, strict=True
    ):
        assert _close(wx, gx)
        assert _close(wkv[0], gkv[0]) and _close(wkv[1], gkv[1])
        assert int(woff.item()) == int(goff.item())
        assert c.offset == oc.offset and _close(
            c.keys[..., : c.offset, :], oc.keys[..., : oc.offset, :]
        )


def test_a_shared_kv_layer_reads_each_rows_own_keys():
    mx.random.seed(1)
    owner, reader = Layer(0, False), Layer(3, True)
    caches, xs, plis = _rows(owner, 2, [4, 7])
    own = [
        owner(x, None, _copy(c), per_layer_input=p)
        for x, c, p in zip(xs, caches, plis, strict=True)
    ]
    want = [
        reader(o[0], None, None, per_layer_input=p, shared_kv=o[1], offset=o[2])
        for o, p in zip(own, plis, strict=True)
    ]
    layer_rows._swap(reader)
    try:
        calls = []
        for o, p in zip(own, plis, strict=True):
            sig = layer_rows.call_signature(
                reader,
                (o[0], None, None),
                {"per_layer_input": p, "shared_kv": o[1], "offset": o[2]},
            )
            assert not isinstance(sig, str), sig
            calls.append(sig)
        got = layer_rows.run_part(reader, calls)
    finally:
        layer_rows.uninstall()
    for w, g in zip(want, got, strict=True):
        assert _close(w[0], g[0])


def test_a_layer_inside_lockstep_rows_parks_and_returns_the_rows_result():
    mx.random.seed(2)
    layer = Layer(0, False)
    caches, xs, plis = _rows(layer, 3, [3, 6, 4])
    own_caches = [_copy(c) for c in caches]
    want = [
        layer(x, None, c, per_layer_input=p)[0]
        for x, c, p in zip(xs, own_caches, plis, strict=True)
    ]
    layer_rows._swap(layer)
    try:
        fns = [
            (lambda x=x, c=c, p=p: layer(x, None, c, per_layer_input=p)[0])
            for x, c, p in zip(xs, caches, plis, strict=True)
        ]
        got = row_lockstep.run_rows(fns)
        assert layer_rows.STATS["calls"] >= 1
    finally:
        layer_rows.uninstall()
    for w, g in zip(want, got, strict=True):
        assert _close(w, g)


def test_rows_object_and_row_arguments_are_declined_when_not_decode_rows():
    layer = Layer(0, False)
    layer_rows._swap(layer)
    try:
        x = mx.zeros((1, 5, D))
        got = layer_rows.call_signature(
            layer, (x, None, KVCache()), {"per_layer_input": mx.zeros((1, 5, P))}
        )
        assert got == "not_one_position"
        assert len(Rows([1, 2])) == 2
    finally:
        layer_rows.uninstall()


def test_the_step_probe_names_the_first_differing_layer(monkeypatch):
    import importlib.util
    import pathlib

    path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "scripts"
        / "research"
        / "generic_rows_step_probe.py"
    )
    spec = importlib.util.spec_from_file_location("generic_rows_step_probe", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)

    def row(delta):
        caches = []
        for layer in range(3):
            c = KVCache()
            c.update_and_fetch(
                mx.ones((1, 1, 4, 8)) + (delta if layer == 1 else 0),
                mx.ones((1, 1, 4, 8)),
            )
            caches.append(c)
        return SimpleNamespace(cache=caches)

    assert probe._first_cache_difference(0, [row(0)], [row(0)]) is None
    assert probe._first_cache_difference(3, [row(0)], [row(1)]) == (3, 0, 1, "keys")


def _plain_llama():
    from mlx_lm.models import llama

    args = llama.ModelArgs(
        model_type="llama", hidden_size=D, num_hidden_layers=1, intermediate_size=64, num_attention_heads=H,
        num_key_value_heads=HKV, rms_norm_eps=1e-5, vocab_size=64, max_position_embeddings=512,
    )  # fmt: skip
    return llama.Model(args).model.layers[0].self_attn, "plain_gqa"


def _qk_norm_qwen3():
    from mlx_lm.models.qwen3 import Attention

    args = SimpleNamespace(
        hidden_size=D, num_attention_heads=H, num_key_value_heads=HKV, head_dim=HD, rms_norm_eps=1e-6, rope_theta=1e4,
        rope_scaling=None, max_position_embeddings=512,
    )  # fmt: skip
    return Attention(args), "qk_norm_gqa"


def _sliding_gemma4():
    from mlx_vlm.models.gemma4.language import Attention

    cfg = SimpleNamespace(
        layer_types=["sliding_attention"] * 4, head_dim=HD, global_head_dim=HD, hidden_size=D, num_attention_heads=H,
        attention_k_eq_v=False, num_global_key_value_heads=HKV, per_layer_config=None, num_key_value_heads=HKV,
        rms_norm_eps=1e-6, rope_traditional=False, sliding_window=16, max_position_embeddings=512, num_hidden_layers=4,
        rope_parameters={"sliding_attention": {"rope_theta": 1e4, "rope_type": "default"}}, num_kv_shared_layers=2,
    )  # fmt: skip
    return Attention(cfg, 0), "sliding_window_attention"


def _sliding_gemma3():
    from mlx_lm.models.gemma3_text import Attention

    args = SimpleNamespace(
        hidden_size=D, num_attention_heads=H, num_key_value_heads=HKV, head_dim=HD, query_pre_attn_scalar=HD, rms_norm_eps=1e-6,
        sliding_window_pattern=6, rope_local_base_freq=1e4, rope_theta=1e6, max_position_embeddings=512, rope_scaling=None,
    )  # fmt: skip
    return Attention(args, 0), "sliding_window_attention"


@pytest.mark.parametrize(
    "build",
    [_plain_llama, _qk_norm_qwen3, _sliding_gemma4, _sliding_gemma3],
    ids=[
        "plain_gqa",
        "qk_norm_gqa",
        "sliding_window_attention",
        "sliding_window_attention_gemma3",
    ],
)
def test_every_block_kind_native_rows_equals_its_native_per_row(build):
    mx.random.seed(3)
    module, kind = build()
    mx.eval(module.parameters())
    block = registry.bind("attention", kind, module, {"sliding_window": 16}, 0)
    assert block.kind == kind and getattr(block, "stackable", True)
    tuple_call = hasattr(module, "use_k_eq_v")
    histories = [4, 9, 6]
    mine, ref = [], []
    for r, n in enumerate(histories):
        p = mx.random.normal((1, n, D), key=mx.random.key(40 + r))
        a, b = KVCache(), KVCache()
        module(p, "causal", a) if not tuple_call else module(p, "causal", a)
        module(p, "causal", b) if not tuple_call else module(p, "causal", b)
        mine.append(a)
        ref.append(b)
    xs = [mx.random.normal((1, 1, D), key=mx.random.key(50 + r)) for r in range(3)]
    want = [block.native(x, None, c) for x, c in zip(xs, ref, strict=True)]
    got = block.native_rows(
        mx.concatenate(xs, axis=0), [None] * 3, mine, [None] * 3, [None] * 3
    )
    out = got[0] if isinstance(got, tuple) else got
    for r in range(3):
        w = want[r][0] if isinstance(want[r], tuple) else want[r]
        assert _close(w, out[r : r + 1]), (kind, r)
        assert mine[r].offset == ref[r].offset
        assert _close(
            mine[r].keys[..., : mine[r].offset, :], ref[r].keys[..., : ref[r].offset, :]
        )


class _MoEBlock(nn.Module):
    """The Qwen3-style sparse block (linear router, softmax top-k, SwitchGLU) as the layer's mlp."""

    def __init__(self, top_k: int = 2) -> None:
        super().__init__()
        from mlx_lm.models.switch_layers import SwitchGLU

        self.top_k = top_k
        self.gate = nn.Linear(D, 8, bias=False)
        self.switch_mlp = SwitchGLU(D, 16, 8)

    def __call__(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        y = self.switch_mlp(x, inds)
        return (y * scores[..., None]).sum(axis=-2).astype(y.dtype)


class MoELayer(nn.Module):
    def __init__(self, idx: int):
        super().__init__()
        attn = _attention(idx, False)
        block = registry.bind(
            "attention", "staged_gqa", attn, {"num_kv_shared_layers": 2}, idx
        )
        self.self_attn = BlockedAttention(
            attn, SimpleNamespace(attention=lambda i: block), idx
        )
        self.input_layernorm = nn.RMSNorm(D)
        self.mlp = _MoEBlock()

    def __call__(self, x, mask=None, cache=None):
        h, _, _ = self.self_attn(
            self.input_layernorm(x), mask, cache, shared_kv=None, offset=None
        )
        x = x + h
        return x + self.mlp(x)


def test_a_sparse_moe_layer_stacks_and_every_row_equals_its_own_call():
    from yunshu_engine.kernels import moe_rows

    mx.random.seed(5)
    layer = MoELayer(0)
    mx.eval(layer.parameters())
    assert layer_rows._stackable_layer(layer)
    assert layer_rows.row_cap(layer) >= 2
    caches, xs = [], []
    for r, n in enumerate([4, 7, 5]):
        c = KVCache()
        layer.self_attn._wrapped(
            mx.random.normal((1, n, D), key=mx.random.key(60 + r)), "causal", c
        )
        caches.append(c)
        xs.append(mx.random.normal((1, 1, D), key=mx.random.key(70 + r)))
    own_caches = [_copy(c) for c in caches]
    want = [layer(x, None, c) for x, c in zip(xs, own_caches, strict=True)]
    moe_rows.install(layer)
    layer_rows._swap(layer)
    try:
        fns = [
            (lambda x=x, c=c: layer(x, None, c))
            for x, c in zip(xs, caches, strict=True)
        ]
        from yunshu_engine import engagement

        moe_before = engagement.cheap("layer_rows_moe")[0]
        before = layer_rows.STATS["calls"]
        got = row_lockstep.run_rows(fns)
        assert layer_rows.STATS["calls"] > before
        assert (
            engagement.cheap("layer_rows_moe")[0] > moe_before
        )  # the MoE block ran batched inside the stacked layer
    finally:
        layer_rows.uninstall()
        moe_rows.uninstall()
    for w, g in zip(want, got, strict=True):
        assert _close(w, g)


def test_a_layer_with_a_router_the_batched_moe_call_does_not_cover_is_not_stackable():
    mx.random.seed(6)
    layer = MoELayer(0)
    layer.mlp = nn.Module()
    layer.mlp.router = nn.Linear(D, 4, bias=False)
    assert not layer_rows._stackable_layer(layer)


def _mrope_attention():
    from mlx_vlm.models.qwen2_vl.language import Attention

    args = SimpleNamespace(
        hidden_size=D, num_attention_heads=H, num_key_value_heads=HKV, rope_theta=1e4, max_position_embeddings=512,
        rope_scaling={"type": "mrope", "mrope_section": [3, 3, 2]},
    )  # fmt: skip
    return Attention(args)


def test_a_multimodal_rotary_attention_binds_and_its_rows_equal_the_one_row_call():
    from yunshu_engine.blocks.attn_stages import StagedGQA, has_mrope

    mx.random.seed(8)
    module = _mrope_attention()
    mx.eval(module.parameters())
    assert has_mrope(module)
    block = StagedGQA(
        module, 0
    )  # the call takes position_ids / position_embeddings: no refusal
    histories = [4, 9, 6]
    mine, ref = [], []
    for r, n in enumerate(histories):
        p = mx.random.normal((1, n, D), key=mx.random.key(80 + r))
        a, b = KVCache(), KVCache()
        module(p, "causal", a)
        module(p, "causal", b)
        mine.append(a)
        ref.append(b)
    xs = [mx.random.normal((1, 1, D), key=mx.random.key(90 + r)) for r in range(3)]
    spare = [_copy(c) for c in ref]  # caches before any call mutates them
    spare2 = [_copy(c) for c in ref]
    spare3 = [_copy(c) for c in ref]
    # each row's own mRoPE positions (the model computes them per row outside the layer): the text position plus a row-specific shift
    ids = [
        mx.broadcast_to(mx.array([[[n + 2 * r]]], dtype=mx.int32), (3, 1, 1))
        for r, n in enumerate(histories)
    ]
    want = [
        module(x, None, c, position_ids=i) for x, c, i in zip(xs, ref, ids, strict=True)
    ]
    native = [
        block.native(x, None, c, position_ids=i)
        for x, c, i in zip(xs, spare, ids, strict=True)
    ]
    for w, g in zip(want, native, strict=True):
        assert _close(w, g)
    # rows stacked: the same positions as ids, one rotary call over the rows
    got = block.native_rows(
        mx.concatenate(xs, axis=0),
        [None] * 3,
        mine,
        [None] * 3,
        [None] * 3,
        position_ids=ids,
    )
    for r in range(3):
        assert _close(want[r], got[r : r + 1]), r
    # the precomputed (cos, sin) path
    cos_sin = [module.rotary_emb(x, i) for x, i in zip(xs, ids, strict=True)]
    again = [
        module(x, None, c, position_embeddings=e)
        for x, c, e in zip(xs, spare2, cos_sin, strict=True)
    ]
    rows = block.native_rows(
        mx.concatenate(xs, axis=0),
        [None] * 3,
        spare3,
        [None] * 3,
        [None] * 3,
        position_embeddings=cos_sin,
    )
    for r in range(3):
        assert _close(again[r], rows[r : r + 1]), r


def _gpt_oss_attention():
    from mlx_vlm.models.gpt_oss.language import AttentionBlock

    cfg = SimpleNamespace(
        head_dim=HD, num_attention_heads=H, num_key_value_heads=HKV, hidden_size=D, rope_theta=1e4, rope_scaling=None, max_position_embeddings=512,
    )  # fmt: skip
    module = AttentionBlock(cfg)
    module.sinks = mx.random.normal(
        (H,), key=mx.random.key(3)
    )  # nonzero: a skipped sink is visible
    return module


def test_attention_sinks_and_the_sm_scale_spelling_are_a_staged_block_stage():
    from yunshu_engine.arch.plan_probes import attention as probe
    from yunshu_engine.blocks.attn_stages import StagedGQA

    mx.random.seed(9)
    module = _gpt_oss_attention()
    mx.eval(module.parameters())
    assert probe.attention_kind(module, {}, 0).kind == "staged_gqa"
    block = StagedGQA(module, 0)
    assert block.scale == module.sm_scale and "sinks" in block.sdpa_extra
    caches, refs, xs = [], [], []
    for r, n in enumerate([4, 8, 6]):
        p = mx.random.normal((1, n, D), key=mx.random.key(100 + r))
        a, b = KVCache(), KVCache()
        module(p, "causal", a)
        module(p, "causal", b)
        caches.append(a)
        refs.append(b)
        xs.append(mx.random.normal((1, 1, D), key=mx.random.key(110 + r)))
    spare = [_copy(c) for c in refs]
    want = [module(x, None, c) for x, c in zip(xs, refs, strict=True)]
    one = [block.native(x, None, c) for x, c in zip(xs, spare, strict=True)]
    for w, g in zip(want, one, strict=True):
        assert _close(w, g)
    rows = block.native_rows(
        mx.concatenate(xs, axis=0), [None] * 3, caches, [None] * 3, [None] * 3
    )
    for r in range(3):
        assert _close(want[r], rows[r : r + 1]), r


class _RouterExpertsBlock(nn.Module):
    """gpt-oss's MoE shape: a linear ``router`` and a SwitchGLU named ``experts``."""

    def __init__(self) -> None:
        super().__init__()
        from mlx_lm.models.switch_layers import SwitchGLU

        self.num_experts_per_tok = 2
        self.router = nn.Linear(D, 8, bias=True)
        self.experts = SwitchGLU(D, 16, 8)

    def __call__(self, x):
        g = self.router(x)
        inds = mx.argpartition(-g, kth=1, axis=-1)[..., :2]
        w = mx.softmax(mx.take_along_axis(g, inds, axis=-1), axis=-1, precise=True)
        y = self.experts(x, inds) * mx.expand_dims(w, axis=-1)
        return y.sum(axis=-2)


def test_a_router_plus_experts_moe_block_is_a_sparse_moe_layer_that_stacks():
    from yunshu_engine.kernels import moe_rows

    block = _RouterExpertsBlock()
    assert moe_rows.is_sparse_moe(block) and moe_rows.top_k_of(block) == 2
    layer = MoELayer(0)
    layer.mlp = block
    mx.eval(layer.parameters())
    assert layer_rows._stackable_layer(layer)
