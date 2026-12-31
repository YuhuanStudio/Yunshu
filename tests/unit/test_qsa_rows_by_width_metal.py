"""Packed Qwen4 steps through the batched QSA path against each row on its own, on real caches (Metal; H90 P1-1).

A real attention layer at the served sizes (quantized, random weights), the served QSA kernels installed, and
steps in a row: two widths, three rows of two widths, a row leaving and one joining, and a row still dense
beside sparse ones. Outputs and every cache's state must equal the per-row path's, bit for bit.
"""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
language = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")

from yunshu_engine.utils.hardware import is_paravirtual_metal  # noqa: E402

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available() or is_paravirtual_metal(),
    reason="the batched QSA kernels need a real Metal GPU",
)

from yunshu_engine import engagement  # noqa: E402
from yunshu_engine.arch.qwen4 import flashnext  # noqa: E402
from yunshu_engine.arch.qwen4.kernels import (  # noqa: E402
    qsa_decode_strided,
    qsa_fused_select,
    qsa_index_capacity,
    qwen4_attn_epilogue,
)

HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 2048, 16, 2, 256
# row: the prefix its cache starts with. The indexer is dense up to 2052 tokens.
LENGTHS = {"a": 2600, "b": 3001, "c": 3407, "d": 1500}
PICTURE = "p"  # a picture row: positions in three axes
LENGTHS |= {PICTURE: 2700} | {r: 2500 + 7 * i for i, r in enumerate("efghijklm")}
# one step after another: {row: window width}
STEPS = [
    {"a": 2, "b": 4},
    {"a": 2, "b": 2, "c": 4},
    {"b": 2, "c": 2},  # a left
    {"b": 2, "c": 2, "d": 2},  # d joins, still dense
    {"a": 4, "b": 4, "c": 2, "d": 2},
    {"a": 2, "b": 2, "c": 2, "d": 2},
    {"a": 2, "p": 2, "b": 2},  # the picture row beside two text rows
    {r: 1 for r in "abcdefghijklm"},  # 13 rows: more than the score kernel's banks
]


@pytest.fixture(scope="module", params=["selection", "selection and epilogue"])
def served(request):
    """The served set has the epilogue, whose dense window records index keys itself (B-571: a second time in a plan)."""
    modules = (qsa_decode_strided, qsa_fused_select, qsa_index_capacity)
    if "epilogue" in request.param:
        modules += (qwen4_attn_epilogue,)
    config = language.TextConfig(
        model_type="qwen4_exp",
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        linear_num_value_heads=48,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=64,
        moe_intermediate_size=64,
        rms_norm_eps=1e-6,
        vocab_size=128,
        max_position_embeddings=16384,
    )
    mx.random.seed(11)
    attention = language.Qwen4ExpAttention(config)
    attention.set_dtype(mx.bfloat16)
    nn.quantize(attention, group_size=64, bits=4)
    mx.eval(attention.parameters())
    # as the family's hooks do: two patch the model's own objects, two the upstream class
    takes = {
        qsa_fused_select: (attention,),
        qwen4_attn_epilogue: (language._QWEN4_BATCH_INVARIANT_FORWARD,),
    }
    for module in modules:
        module.install(*takes.get(module, ()))
    yield attention
    for module in reversed(modules):
        module.uninstall()


def _normal(shape, seed):
    mx.random.seed(seed)
    return (mx.random.normal(shape) * 0.5).astype(mx.bfloat16)


def _cache(row, attention):
    n, seed = LENGTHS[row], ord(row)
    cache = language.QSAKVCache()
    cache.update_and_fetch(
        _normal((1, KV_HEADS, n, HEAD_DIM), seed),
        _normal((1, KV_HEADS, n, HEAD_DIM), seed + 100),
    )
    cache.update_indexer(
        _normal((1, n, attention.indexer.head_dim), seed + 200),
        mx.arange(n, dtype=mx.int32)[None],
    )
    return cache


def _state(cache):
    n = cache.offset
    out = {
        "offset": n,
        "index_offset": getattr(cache, "index_offset", None),
        "keys": cache.keys[..., :n, :],
        "values": cache.values[..., :n, :],
        "index_keys": cache.index_keys,
        "index_position_ids": cache.index_position_ids,
        "index_block_keys": getattr(cache, "index_block_keys", None),
    }
    mx.eval([v for v in out.values() if isinstance(v, mx.array)])
    return out


def _same(a, b, field=""):
    if field == "index_block_keys" and (a is None or b is None):
        return True  # pooled from the index keys when first needed: a dense window alone has not needed them yet
    if isinstance(a, mx.array) or isinstance(b, mx.array):
        return a.shape == b.shape and a.dtype == b.dtype and bool(mx.array_equal(a, b))
    return a == b


def test_batched_steps_equal_the_rows_on_their_own(served):
    attention = served
    fwd = language._QWEN4_BATCH_INVARIANT_FORWARD
    alone = {row: _cache(row, attention) for row in LENGTHS}
    packed = {row: _cache(row, attention) for row in LENGTHS}
    before = {
        name: engagement.value(name)
        for name in ("qsa.planned.calls", "qsa.planned.rows", "qsa.planned.dense_rows")
    }
    attended = flashnext._SLOTS_ON[0]
    groups, lone = flashnext._C_QSA_WIDTH_GROUPS[0], flashnext._C_QSA_LONE_ROWS[0]
    differences = []
    for step, widths in enumerate(STEPS):
        rows = list(widths)
        windows = {
            r: _normal((1, widths[r], HIDDEN), 1000 * (step + 1) + ord(r)) for r in rows
        }

        def inputs(caches, r, windows=windows, widths=widths):
            start = caches[r].offset
            position = (start + mx.arange(widths[r], dtype=mx.int32))[None]
            if r == PICTURE:
                position = mx.broadcast_to(position[None], (3, 1, widths[r]))
            mask = language._create_qwen3_5_attention_mask(windows[r], caches[r])
            return position, mask

        want = {}
        for r in rows:
            position, mask = inputs(alone, r)
            want[r] = fwd._qsa_attention(
                attention, windows[r], alone[r], position, mask
            )
            mx.eval(want[r])
        given = [inputs(packed, r) for r in rows]
        ends = [sum(widths[r] for r in rows[: i + 1]) for i in range(len(rows))]
        got = flashnext.qsa_rows(
            fwd,
            attention,
            mx.concatenate([windows[r] for r in rows], axis=1),
            [(end - widths[r], end) for r, end in zip(rows, ends, strict=True)],
            [packed[r] for r in rows],
            [position for position, _ in given],
            [mask for _, mask in given],
        )
        mx.eval(got)
        for r, part in zip(rows, got, strict=True):
            if not _same(part, want[r]):
                gap = mx.max(
                    mx.abs(part.astype(mx.float32) - want[r].astype(mx.float32))
                ).item()
                differences.append(f"step {step} row {r}: output differs by {gap}")
            mine, theirs = _state(packed[r]), _state(alone[r])
            recorded = mine["index_keys"].shape[1]
            if recorded != mine["offset"]:
                differences.append(
                    f"step {step} row {r}: {recorded} index keys for {mine['offset']} positions"
                )
            differences += [
                f"step {step} row {r}: cache {field} differs"
                for field in mine
                if not _same(mine[field], theirs[field], field)
            ]
    assert not differences, "\n".join(differences)
    gained = {name: engagement.value(name) - n for name, n in before.items()}
    print(
        f"{gained} width_groups {flashnext._C_QSA_WIDTH_GROUPS[0] - groups}"
        f" lone_rows {flashnext._C_QSA_LONE_ROWS[0] - lone}"
    )
    # the batched path was entered: steps 3-6 and the two-row groups of two positions
    assert gained["qsa.planned.calls"] >= 4
    assert gained["qsa.planned.rows"] >= 8
    assert gained["qsa.planned.dense_rows"] >= 1
    assert flashnext._SLOTS_ON[0] > attended  # the batched attention launch too
    assert flashnext._C_QSA_WIDTH_GROUPS[0] - groups >= 2
