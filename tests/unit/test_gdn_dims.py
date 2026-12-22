"""The Flash-Next GDN gates read the layer's own geometry, so a family with other head counts or width on this block engages them.

First real-checkpoint run of Qwen4-35B-A3B (hidden 2048, 32 value heads, conv 8192): "Kernel fallback qwen4_gdn_verify ... plan=not built"
because the gates compared against the preview's constants (hidden 2560, 48 value heads, conv 10240)."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from yunshu_engine.kernels.omlx_q4 import gdn_prework as prework

PREVIEW = SimpleNamespace(
    hidden_size=2560, num_k_heads=16, num_v_heads=48, head_k_dim=128, head_v_dim=128
)
OFFICIAL = SimpleNamespace(
    hidden_size=2048, num_k_heads=16, num_v_heads=32, head_k_dim=128, head_v_dim=128
)


class Cache(list):
    lengths = None
    left_padding = None
    is_speculating = False


def states(dims, rows=1):
    return Cache(
        [
            mx.zeros((rows, 3, dims.conv_dim), dtype=mx.bfloat16),
            mx.zeros((rows, *dims.state_shape), dtype=mx.float32),
        ]
    )


@pytest.mark.parametrize(
    ("layer", "conv", "hidden"), [(PREVIEW, 10240, 2560), (OFFICIAL, 8192, 2048)]
)
def test_dims_come_from_the_layer(layer, conv, hidden):
    dims = prework._gdn_dims(layer)
    assert (dims.conv_dim, dims.hidden) == (conv, hidden)


def test_an_object_that_is_not_a_gdn_layer_has_no_dims():
    assert prework._gdn_dims(None) is None
    assert prework._gdn_dims(SimpleNamespace(hidden_size=1)) is None
    assert (
        prework._qwen4_verify_state_eligible(mx.zeros((1, 1, 8)), Cache(), None)
        is False
    )
    assert (
        prework._qwen4_decode_state_eligible(mx.zeros((1, 1, 8)), Cache(), None)
        is False
    )


@pytest.mark.parametrize("layer", [PREVIEW, OFFICIAL])
def test_the_state_gates_admit_the_layers_own_shapes_only(layer):
    dims = prework._gdn_dims(layer)
    row = mx.zeros((1, 1, dims.hidden), dtype=mx.bfloat16)
    window = mx.zeros((1, 3, dims.hidden), dtype=mx.bfloat16)
    assert prework._qwen4_decode_state_eligible(row, states(dims), dims)
    assert prework._qwen4_verify_state_eligible(window, states(dims), dims)
    batch = mx.zeros((4, 1, dims.hidden), dtype=mx.bfloat16)
    assert prework._qwen4_batch_decode_state_eligible(batch, states(dims, 4), dims)
    other = prework._gdn_dims(PREVIEW if layer is OFFICIAL else OFFICIAL)
    assert not prework._qwen4_decode_state_eligible(row, states(other), dims)
    assert not prework._qwen4_verify_state_eligible(window, states(other), dims)


def test_the_decode_state_gate_rejects_every_non_canonical_axis():
    """11-12 triage row 319: rows, dtypes and left padding, one at a time."""
    dims = prework._gdn_dims(OFFICIAL)
    row = mx.zeros((1, 1, dims.hidden), dtype=mx.bfloat16)
    ok = prework._qwen4_decode_state_eligible
    assert ok(row, states(dims), dims)
    assert not ok(mx.zeros((2, 1, dims.hidden), dtype=mx.bfloat16), states(dims), dims)
    assert not ok(row.astype(mx.float32), states(dims), dims)
    conv, recurrent = states(dims)
    assert not ok(row, Cache([conv.astype(mx.float32), recurrent]), dims)
    assert not ok(row, Cache([conv, recurrent.astype(mx.bfloat16)]), dims)
    padded = states(dims)
    padded.left_padding = mx.zeros((1,), dtype=mx.int32)
    assert not ok(row, padded, dims)
