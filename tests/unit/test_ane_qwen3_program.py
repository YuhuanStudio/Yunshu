"""Qwen3 decoder-layer MIL builder (CPU only): text constraints, packing helpers, and the numpy reference against HF Qwen3."""

from __future__ import annotations

import re

import numpy as np
import pytest

from yunshu_engine.ane import qwen3_program as q

NH, NKV, HD, C, FF = 4, 2, 16, 32, 48


def _layer(rng):
    r = lambda *s: rng.normal(0, 0.1, s).astype(np.float32)  # noqa: E731
    return q.Qwen3Layer(
        1 + r(C), 1 + r(C), 1 + r(HD), 1 + r(HD), r(NH * HD, C), r(NKV * HD, C), r(NKV * HD, C),
        r(C, NH * HD), r(FF, C), r(FF, C), r(C, FF),
    )  # fmt: skip


def test_program_text_obeys_device_limits_and_is_deterministic():
    lw = _layer(np.random.default_rng(0))
    mil, blob = q.qwen3_program([lw, lw], 16, NH, NKV, HD)
    assert mil == q.qwen3_program([lw, lw], 16, NH, NKV, HD)[0]
    assert "concat" not in mil and " gelu" not in mil
    for op in (
        "softmax",
        "sigmoid",
        "reduce_mean",
        "rsqrt",
        "a_mask",
        "b_cos",
        "c_sin",
    ):
        assert op in mil
    assert len(blob) > 5000
    assert q.input_shapes(16, C, HD) == [(16, 16), (HD, 16), (HD, 16), (C, 16)]


def test_bad_dims_rejected():
    lw = _layer(np.random.default_rng(0))
    with pytest.raises(ValueError):
        q.qwen3_program([lw], 16, 3, 2, HD)


def test_packed_mask_and_positions():
    m = q.packed_causal_mask([3, 2], 8)
    assert (
        m[0, 1] < -1 and m[1, 0] == 0 and m[3, 2] < -1 and m[4, 3] == 0 and m[6, 6] == 0
    )
    assert list(q.packed_positions([3, 2], 8)) == [0, 1, 2, 0, 1, 0, 0, 0]


def test_rotate_half_matrix_matches_definition():
    t = np.arange(HD, dtype=np.float32)
    assert np.allclose(
        q.rotate_half_matrix(HD) @ t, np.concatenate([-t[HD // 2 :], t[: HD // 2]])
    )


def test_reference_matches_huggingface_and_packing_is_independent():
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    cfg = tr.Qwen3Config(
        vocab_size=50, hidden_size=C, intermediate_size=FF, num_hidden_layers=2, num_attention_heads=NH,
        num_key_value_heads=NKV, head_dim=HD, rms_norm_eps=1e-6, rope_theta=1_000_000.0, max_position_embeddings=64,
        tie_word_embeddings=True,
    )  # fmt: skip
    torch.manual_seed(0)
    model = tr.Qwen3Model(cfg).eval()
    layers = []
    for ly in model.layers:
        a, m = ly.self_attn, ly.mlp
        g = lambda t: t.detach().numpy().astype(np.float32)  # noqa: E731
        layers.append(
            q.Qwen3Layer(
                g(ly.input_layernorm.weight), g(ly.post_attention_layernorm.weight), g(a.q_norm.weight), g(a.k_norm.weight),
                g(a.q_proj.weight), g(a.k_proj.weight), g(a.v_proj.weight), g(a.o_proj.weight),
                g(m.gate_proj.weight), g(m.up_proj.weight), g(m.down_proj.weight),
            )
        )  # fmt: skip
    ids = torch.tensor([[3, 7, 1, 9, 4, 2, 8]])
    x = model.embed_tokens(ids)[0].detach().numpy()
    t = x.shape[0]
    cos, sin = q.rope_tables(np.arange(t), HD)
    mask = q.packed_causal_mask([t], t)
    h = x
    for lw in layers:
        h = q.reference_layer(h, lw, mask, cos, sin, NH, NKV, HD)
    with torch.inference_mode():
        final = model.norm(torch.from_numpy(h)[None])[0].numpy()
        want = model(input_ids=ids).last_hidden_state[0].numpy()
    assert np.allclose(final, want, atol=1e-4)
    # two sequences packed into one call equal two separate calls
    a_ids, b_ids = [3, 7, 1, 9], [4, 2, 8]
    table = model.embed_tokens.weight.detach().numpy()
    xs = np.concatenate([table[a_ids], table[b_ids]])
    T = len(xs)
    cos2, sin2 = q.rope_tables(q.packed_positions([4, 3], T), HD)
    m2 = q.packed_causal_mask([4, 3], T)
    hp = xs
    for lw in layers:
        hp = q.reference_layer(hp, lw, m2, cos2, sin2, NH, NKV, HD)
    for ids_, sl in ((a_ids, slice(0, 4)), (b_ids, slice(4, 7))):
        n = len(ids_)
        c1, s1 = q.rope_tables(np.arange(n), HD)
        hs = table[ids_]
        for lw in layers:
            hs = q.reference_layer(
                hs, lw, q.packed_causal_mask([n], n), c1, s1, NH, NKV, HD
            )
        assert np.allclose(hp[sl], hs, atol=1e-4)


def test_w8_program_streams_half_the_weight_bytes_and_dequantises_on_the_device():
    lw = _layer(np.random.default_rng(0))
    mil16, blob16 = q.qwen3_program([lw], 16, NH, NKV, HD)
    mil8, blob8 = q.qwen3_program([lw], 16, NH, NKV, HD, w8=True)
    assert "dequantize" in mil8 and "int8" in mil8 and "dequantize" not in mil16
    assert len(blob8) < 0.6 * len(blob16)


def test_per_layer_scales_reach_the_program_and_calibration_separates_tiny_and_outlier_inputs():
    rng = np.random.default_rng(0)
    layers = [_layer(rng), _layer(rng)]
    t = 12
    cos, sin = q.rope_tables(np.arange(t), HD)
    mask = q.packed_causal_mask([t], t)
    x = (rng.normal(size=(t, C)) * 0.02).astype(
        np.float32
    )  # tiny, like layer-0 embeddings
    sc = q.calibrate_scales(layers, x, mask, cos, sin, NH, NKV, HD)
    assert len(sc) == 2 and set(sc[0]) == {"in", "q", "k", "post"}
    assert sc[0]["in"] > 1.0  # tiny activations are blown up, not flushed
    big = x.copy()
    big[0, 3] = 6000.0  # a massive-activation channel
    assert q.calibrate_scales(layers, big, mask, cos, sin, NH, NKV, HD)[0]["in"] < 0.05
    mil_a, _ = q.qwen3_program(
        layers[:1],
        t,
        NH,
        NKV,
        HD,
        scales=[{"in": 8.0, "q": 2.0, "k": 4.0, "post": 0.25}],
    )
    mil_b, _ = q.qwen3_program(layers[:1], t, NH, NKV, HD)
    assert "fp16(8.00000000)" in mil_a and "fp16(8.00000000)" not in mil_b


def test_reference_taps_end_at_the_post_attention_residual_and_every_tap_builds():
    rng = np.random.default_rng(0)
    lw = _layer(rng)
    t = 12
    x = rng.normal(size=(t, C)).astype(np.float32)
    cos, sin = q.rope_tables(np.arange(t), HD)
    mask = q.packed_causal_mask([t], t)
    taps = q.reference_taps(x, lw, mask, cos, sin, NH, NKV, HD)
    assert np.allclose(
        taps["attn"], q._post_attention(x, lw, mask, cos, sin, NH, NKV, HD).T, atol=1e-5
    )
    assert (
        taps["sc"].shape == (NH * t, t)
        and taps["qr"].shape == (NH * HD, t)
        and taps["h1"].shape == (C, t)
    )
    assert np.allclose(taps["pr"].reshape(NH, t, t).sum(-1), 1.0, atol=1e-5)
    for name, rows in taps.items():
        mil, _ = q.qwen3_program([lw], t, NH, NKV, HD, tap=name)
        assert f"tensor<fp16, [1, 1, {rows.shape[0]}, {t}]>" in mil or name in (
            "h1",
            "attn",
        ), name
        assert rows.shape[0] == q.tap_channels(name, C, NH, HD, t), name


def test_input_names_sort_in_binding_order():
    lw = _layer(np.random.default_rng(0))
    mil, _ = q.qwen3_program([lw], 16, NH, NKV, HD)
    sig = mil.split("func main<ios18>(")[1].split(") {")[0]
    names = [
        part.strip().split()[-1]
        for part in sig.split(", ")
        if "tensor_buffer" in part or part.strip().split()[-1] in ("x",)
    ]
    names = [n for n in re.findall(r"\]> (\w+)", sig)]
    assert names == ["a_mask", "b_cos", "c_sin", "x"] and names == sorted(names)
