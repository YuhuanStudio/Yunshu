"""blocks.attn_chain: the fused attention prologue / epilogue equal upstream's ops bit for bit."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
if not mx.metal.is_available():  # pragma: no cover
    pytest.skip("needs an Apple GPU", allow_module_level=True)

from mlx_vlm.models.qwen3_5.config import TextConfig  # noqa: E402
from mlx_vlm.models.qwen3_5.language import Qwen3_5Attention  # noqa: E402

from yunshu_engine.blocks import attn_chain  # noqa: E402
from yunshu_engine.blocks.linear import LaneLinear  # noqa: E402
from yunshu_engine.blocks import linear as lane_linear  # noqa: E402
from yunshu_engine.kernels.tensorfold import lane_qmm  # noqa: E402


def _attention(heads=24, kv=4, dim=256, hidden=512, partial=0.25):
    cfg = TextConfig(
        model_type="qwen3_5_text",
        hidden_size=hidden,
        intermediate_size=512,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_hidden_layers=4,
        num_attention_heads=heads,
        rms_norm_eps=1e-6,
        vocab_size=100,
        num_key_value_heads=kv,
        max_position_embeddings=65536,
        head_dim=dim,
        rope_parameters={
            "type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": partial,
            "mrope_section": [11, 11, 10],
        },
    )
    attn = Qwen3_5Attention(cfg)
    attn.set_dtype(mx.bfloat16)
    attn.q_norm.weight = (mx.random.normal((dim,)) * 0.3 + 1.0).astype(mx.bfloat16)
    attn.k_norm.weight = (mx.random.normal((dim,)) * 0.3 + 1.0).astype(mx.bfloat16)
    return attn


def _bits(a):
    return np.array(a.astype(mx.float32)).view(np.uint32)


def _inputs(w, heads, kv, dim, seed):
    mx.random.seed(seed)
    q = (mx.random.normal((1, w, heads * dim * 2)) * 2).astype(mx.bfloat16)
    k = (mx.random.normal((1, w, kv * dim)) * 2).astype(mx.bfloat16)
    v = mx.random.normal((1, w, kv * dim)).astype(mx.bfloat16)
    depths = mx.array([0, 1, 2, 2, 3, 1, 4, 4, 5] * 15, dtype=mx.int32)[:w]
    pos = mx.contiguous(mx.broadcast_to((30001 + depths)[None, None], (3, 1, w)))
    return q, k, v, pos


@pytest.mark.parametrize("w", [1, 5, 16, 40])
@pytest.mark.parametrize("dim,heads,kv", [(256, 24, 4), (128, 16, 8), (64, 8, 2)])
def test_prologue_is_bit_identical_to_upstream(w, dim, heads, kv):
    at = _attention(heads=heads, kv=kv, dim=dim)
    q, k, v, pos = _inputs(w, heads, kv, dim, 100 + w)
    assert attn_chain.usable(at, pos, q, k)
    ref = at._prepare_projected_qkv(q, k, v, None, pos, None, None)
    got = attn_chain.prepare_qkv(at, q, k, v, None, pos)
    assert isinstance(got[3], attn_chain.GateRef)
    gate = got[3].array()
    mx.eval(*ref[:4], got[0], got[1], got[2], gate)
    for name, a, b in zip(
        ("q", "k", "v", "gate"), ref[:4], (got[0], got[1], got[2], gate), strict=True
    ):
        assert a.shape == b.shape and a.dtype == b.dtype, name
        assert np.array_equal(_bits(a), _bits(b)), name


def test_prologue_with_a_full_rotary_dim_and_a_cache():
    from mlx_lm.models.cache import KVCache

    at = _attention(partial=1.0)
    q, k, v, pos = _inputs(7, 24, 4, 256, 5)
    c_ref, c_got = KVCache(), KVCache()
    ref = at._prepare_projected_qkv(q, k, v, c_ref, pos, None, None)
    got = attn_chain.prepare_qkv(at, q, k, v, c_got, pos)
    mx.eval(*ref[:3], got[0], got[1], got[2])
    for a, b in zip(ref[:3], got[:3], strict=True):
        assert np.array_equal(_bits(a), _bits(b))
    assert c_ref.offset == c_got.offset == 7


def test_falls_back_without_the_fused_path():
    at = _attention()
    at.rotary_emb.fused_apply = False
    q, k, v, pos = _inputs(3, 24, 4, 256, 1)
    assert not attn_chain.usable(at, pos, q, k)
    out = attn_chain.prepare_qkv(at, q, k, v, None, pos)
    ref = at._prepare_projected_qkv(q, k, v, None, pos, None, None)
    assert not isinstance(out[3], attn_chain.GateRef)
    assert np.array_equal(_bits(out[0]), _bits(ref[0]))


def test_an_attention_without_norms_takes_the_upstream_function():
    from types import SimpleNamespace

    seen = []

    def upstream(*args):
        seen.append(args)
        return "upstream"

    at = SimpleNamespace(_prepare_projected_qkv=upstream)
    pos = mx.zeros((3, 1, 2), dtype=mx.int32)
    assert attn_chain.prepare_qkv(at, "q", "k", "v", None, pos) == "upstream"
    assert seen and seen[0][-2:] == (None, None)


def test_epilogue_arithmetic_probe_found():
    assert attn_chain.epilogue_available()


@pytest.mark.parametrize("w,heads,dim", [(1, 24, 256), (16, 16, 128), (40, 8, 64)])
def test_epilogue_is_bit_identical(w, heads, dim):
    mx.random.seed(w)
    qp = (mx.random.normal((1, w, heads * dim * 2)) * 6).astype(mx.bfloat16)
    out = (mx.random.normal((1, heads, w, dim)) * 3).astype(mx.bfloat16)
    ref_gate = mx.split(qp.reshape(1, w, heads, -1), 2, axis=-1)[1].reshape(1, w, -1)
    ref = out.transpose(0, 2, 1, 3).reshape(1, w, -1) * mx.sigmoid(ref_gate)
    got = attn_chain.gated_output(out, attn_chain.GateRef(qp, heads, dim))
    assert got.shape == ref.shape
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()


def test_epilogue_on_a_transposed_attention_output():
    heads, dim, w = 24, 256, 9
    mx.random.seed(3)
    qp = (mx.random.normal((1, w, heads * dim * 2)) * 6).astype(mx.bfloat16)
    base = (mx.random.normal((1, w, heads, dim)) * 3).astype(mx.bfloat16)
    out = base.transpose(
        0, 2, 1, 3
    )  # a view, like an attention kernel's [B, L, H, D] result
    gate = mx.split(qp.reshape(1, w, heads, -1), 2, axis=-1)[1].reshape(1, w, -1)
    ref = out.transpose(0, 2, 1, 3).reshape(1, w, -1) * mx.sigmoid(gate)
    got = attn_chain.gated_output(out, attn_chain.GateRef(qp, heads, dim))
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()


def test_gated_output_with_an_array_gate_is_the_unfused_ops():
    out = (mx.random.normal((1, 4, 3, 64)) * 2).astype(mx.bfloat16)
    gate = (mx.random.normal((1, 3, 4 * 64)) * 2).astype(mx.bfloat16)
    ref = out.transpose(0, 2, 1, 3).reshape(1, 3, -1) * mx.sigmoid(gate)
    got = attn_chain.gated_output(out, gate)
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()


@pytest.mark.skipif(not lane_qmm.ready(), reason="lane arithmetic self-test failed")
@pytest.mark.parametrize("rows", [1, 16, 17, 40])
def test_o_projection_with_epilogue_sums_is_bit_identical(rows, monkeypatch):
    monkeypatch.setattr(lane_linear, "STOCK_ROWS", 0)
    monkeypatch.setattr(lane_qmm, "_xs_cache", {})
    monkeypatch.setattr(lane_linear, "_SUM_REUSE", True)
    heads, dim, n = 8, 128, 256
    k = heads * dim
    mx.random.seed(11)
    lin = nn.Linear(k, n, bias=False)
    lin.set_dtype(mx.bfloat16)
    o_proj = LaneLinear.from_quantized(
        nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
    )
    qp = (mx.random.normal((1, rows, k * 2)) * 4).astype(mx.bfloat16)
    out = (mx.random.normal((1, heads, rows, dim)) * 2).astype(mx.bfloat16)
    gate = mx.split(qp.reshape(1, rows, heads, -1), 2, axis=-1)[1].reshape(1, rows, -1)
    expected = o_proj(out.transpose(0, 2, 1, 3).reshape(1, rows, -1) * mx.sigmoid(gate))
    act = attn_chain.gated_output(
        out, attn_chain.GateRef(qp, heads, dim), consumer=o_proj
    )
    hit = lane_qmm._xs_cache[id(act)]
    assert hit[0] is act
    got = o_proj(act)
    assert mx.array_equal(got.view(mx.uint16), expected.view(mx.uint16)).item()
