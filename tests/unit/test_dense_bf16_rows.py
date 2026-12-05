"""A bf16 dense checkpoint runs the dense layer (MS-048): its float projections are row-exact per projection (the multi-row GEMV where it repeats the stock
one-row kernel, one stock call per row elsewhere), so a row's bits do not depend on the rows beside it. fp16 / fp32 stay generic."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_lm")

from yunshu_engine.blocks import linear as shared_linear  # noqa: E402
from yunshu_engine.round_driver import dense  # noqa: E402


def _llama(
    hidden=256, inter=512, heads=4, kv=2, head_dim=64, dtype=mx.bfloat16, bias=False
):
    from mlx_vlm.models import llama

    mx.random.seed(1)
    model = llama.Model(
        llama.ModelConfig(
            model_type="llama",
            hidden_size=hidden,
            num_hidden_layers=2,
            intermediate_size=inter,
            num_attention_heads=heads,
            num_key_value_heads=kv,
            head_dim=head_dim,
            rms_norm_eps=1e-6,
            vocab_size=512,
            max_position_embeddings=512,
            rope_theta=1e4,
            tie_word_embeddings=True,
            attention_bias=bias,
        )
    )
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("rows", [2, 3, 8, 11])
def test_float_rows_equal_the_one_row_calls(rows):
    lin = nn.Linear(2048, 1024, bias=False)
    lin.weight = (lin.weight * 0.05).astype(mx.bfloat16)
    x = mx.random.normal((rows, 2048)).astype(mx.bfloat16)
    ref = mx.concatenate([lin(x[r : r + 1]) for r in range(rows)])
    got = shared_linear.float_rows(lin, x)
    assert got.shape == ref.shape and bool(mx.array_equal(got, ref))
    assert shared_linear.float_rows_exact(lin, x)


def test_a_float_embedding_head_is_read_row_exact():
    emb = nn.Embedding(4096, 2048)
    emb.weight = (emb.weight * 0.05).astype(mx.bfloat16)
    x = mx.random.normal((5, 2048)).astype(mx.bfloat16)
    ref = mx.concatenate([emb.as_linear(x[r : r + 1]) for r in range(5)])
    got = shared_linear.head_rows(_Body(emb), None, x)
    assert bool(mx.array_equal(got, ref))


class _Body:
    def __init__(self, emb):
        self.embed_tokens = emb


def test_a_bf16_dense_model_is_row_exact_per_projection_and_a_float32_or_float16_one_is_not():
    assert dense.rows_exact(_llama().language_model)
    # down_proj K = 4096 on N = 256 is K >= 16 * N: stock takes the split-K GEMV, which the multi-row kernel does not repeat;
    # that projection runs one stock call per row (still row-exact), the model stays on the dense layer
    split = _llama(inter=4096)
    assert not shared_linear.float_projection_ok(
        split.language_model.model.layers[0].mlp.down_proj
    )
    assert dense.rows_exact(split.language_model), dense.why_not(split.language_model)
    for dtype in (mx.float32, mx.float16):
        lm = _llama(dtype=dtype).language_model
        assert not dense.rows_exact(lm)
        assert "not bf16" in dense.why_not(lm)
    # a bf16 bias joins the accumulator before the one rounding
    assert dense.rows_exact(_llama(bias=True).language_model)


def test_a_projection_that_does_not_qualify_runs_one_stock_call_per_row():
    lin = nn.Linear(1000, 64, bias=False)  # K not a multiple of 128
    lin.weight = lin.weight.astype(mx.bfloat16)
    x = mx.random.normal((3, 1000)).astype(mx.bfloat16)
    ref = mx.concatenate([lin(x[r : r + 1]) for r in range(3)])
    assert not shared_linear.float_projection_ok(lin)
    assert bool(mx.array_equal(shared_linear.float_rows(lin, x), ref))


@pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="the multi-row GEMV and the ragged attention are Metal",
)
@pytest.mark.parametrize(
    ("bias", "inter", "hidden", "heads", "f32_bias"),
    [
        (False, 512, 256, 4, False),
        (True, 512, 256, 4, False),
        # down_proj is a split-K shape, one stock call per row
        (False, 4096, 256, 4, False),
        (True, 4096, 256, 4, False),  # split-K plus a bf16 bias
        (False, 8192, 256, 4, False),  # a deeper split-K
        (False, 448, 256, 4, False),  # K of down_proj is not a multiple of 128
        # K of the qkv / gate / up projections is not a multiple of 128
        (False, 512, 192, 3, False),
        # a float32 bias: the projection is not the bf16 GEMV
        (True, 512, 256, 4, True),
    ],
)
def test_a_bf16_dense_row_beside_others_equals_its_solo_run_bit_for_bit(
    bias, inter, hidden, heads, f32_bias
):
    """The identity gate on the real kernels: four rows decoding together on the dense layer give every row the tokens and logprobs of
    its solo run, and spec on == spec off (n-gram windows)."""
    from tests.support.round_driver_dense_support import VOCAB, make
    from tests.support.round_driver_textlm_support import prompt
    from tests.unit.test_round_driver_dense import _Handle, _ngram_request, _run

    mx.set_default_device(mx.gpu)
    from mlx_vlm.models import llama

    mx.random.seed(2)
    model = llama.Model(
        llama.ModelConfig(
            model_type="llama",
            hidden_size=hidden,
            num_hidden_layers=2,
            intermediate_size=inter,
            num_attention_heads=heads,
            num_key_value_heads=1 if heads == 3 else 2,
            head_dim=64,
            rms_norm_eps=1e-6,
            vocab_size=VOCAB,
            max_position_embeddings=512,
            rope_theta=1e4,
            tie_word_embeddings=True,
            attention_bias=bias,
        )
    )
    model.set_dtype(mx.bfloat16)
    if f32_bias:
        for layer in model.language_model.model.layers:
            for proj in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.self_attn.o_proj,
            ):
                proj.bias = proj.bias.astype(mx.float32)
    mx.eval(model.parameters())
    lm = model.language_model
    assert dense.rows_exact(lm), dense.why_not(lm)
    adapter = model

    def run(prompts, ngram):
        d = make(adapter, True)
        handles = [_Handle() for _ in prompts]
        reqs = [
            _ngram_request(adapter, p, 40, ngram, h, logprobs=True, top_logprobs=2)
            for p, h in zip(prompts, handles, strict=True)
        ]
        out = _run(d, reqs)
        return [[(e.token, e.logprob) for e in out[h]] for h in handles]

    prompts = [prompt(12), prompt(20, 3), prompt(9, 5), prompt(16, 7)]
    solo = [run([p], False)[0] for p in prompts]
    together = run(prompts, False)
    assert together == solo, "a row's tokens or logprobs depended on the rows beside it"
    spec = run(prompts, True)
    assert spec == solo, "spec on != spec off"
