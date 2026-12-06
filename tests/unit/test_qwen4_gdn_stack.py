import mlx.core as mx

from yunshu_engine.arch.qwen4.kernels import qwen4_gdn


class Layer:
    pass


def test_stack_reused_when_rows_unchanged_and_rebuilt_otherwise():
    layer = Layer()
    stacked = mx.arange(12, dtype=mx.float32).reshape(3, 4)
    parts = [stacked[i : i + 1] for i in range(3)]
    qwen4_gdn._STACKS[id(layer)] = {1: (parts, stacked)}
    caches = [{1: p} for p in parts]
    assert qwen4_gdn._stacked(layer, 1, caches) is stacked
    # a leaving row, an aborted row (entry replaced) and a joining row each restack from the entries
    for rows in (
        caches[1:],
        [caches[0], {1: mx.zeros((1, 4))}, caches[2]],
        [*caches, {1: mx.ones((1, 4))}],
    ):
        got = qwen4_gdn._stacked(layer, 1, rows)
        assert got is not stacked
        assert mx.array_equal(got, mx.concatenate([c[1] for c in rows], axis=0)).item()
    qwen4_gdn._STACKS.pop(id(layer))
