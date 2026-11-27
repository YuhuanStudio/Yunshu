"""APC checkpoint grid of the generic layer (path_matrix prefill_stride_rule / generic)."""

from yunshu_engine.runner_build import apc_prefill_stride


def test_generic_layer_takes_the_prefill_grid():
    # the model's own stock forward is not split-invariant: checkpoints sit on the grid, hit == cold spans
    assert apc_prefill_stride(False, False, False, 2048, generic=True) == 2048


def test_no_grid_without_a_reason():
    assert apc_prefill_stride(False, False, False, 2048) == 0
    assert apc_prefill_stride(True, True, False, 2048) == 2048
