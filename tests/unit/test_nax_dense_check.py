"""CPU-only logic of the NAX dense route (the kernel itself needs an M5): tile validity, row padding, shape census."""

from scripts.research import nax_dense_check as chk


def test_every_candidate_tile_is_a_valid_nax_tile():
    for bm, bn, bk, wm, wn in chk.TILES:
        assert (bm // wm) % 16 == 0 and (bn // wn) % 16 == 0 and bk % 32 == 0


def test_shapes_of_counts_dense_bf16_layer_projections_only():
    h = [
        {
            "model.layers.0.self_attn.q_proj.weight": {
                "dtype": "BF16",
                "shape": [2048, 2560],
            },
            "model.layers.1.self_attn.q_proj.weight": {
                "dtype": "BF16",
                "shape": [2048, 2560],
            },
            "model.layers.0.mlp.up_proj.weight": {
                "dtype": "U32",
                "shape": [10240, 320],
            },
            "model.embed_tokens.weight": {"dtype": "BF16", "shape": [262144, 2560]},
            "model.layers.0.per_layer_input_gate.weight": {
                "dtype": "BF16",
                "shape": [256, 2560],
            },
            "model.layers.0.norm.weight": {"dtype": "BF16", "shape": [2560]},
        }
    ]
    assert dict(chk.shapes_of(h)) == {(2048, 2560): 2}


def test_padded_rows_is_the_next_tile_multiple():
    from yunshu_engine.kernels import nax_dense

    assert [nax_dense.padded_rows(m, 64) for m in (1, 64, 65, 300)] == [
        64,
        64,
        128,
        320,
    ]
    assert nax_dense.tile_ok(nax_dense.STOCK_TILE)
