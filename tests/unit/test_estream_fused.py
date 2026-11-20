"""The fused router + experts kernels read an expert stream arena by slot with the resident bits."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.switch_layers import SwitchGLU

from yunshu_engine.arch.qwen4.kernels.tf_flash_next import experts as ex

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")

E, D, H, K, ROWS = 64, 512, 512, 4, 3


@pytest.mark.parametrize("bits,group", [(4, 32), (2, 64)])
def test_slot_read_equals_resident(bits, group):
    mx.random.seed(3)
    sw = SwitchGLU(D, H, E)
    sw.set_dtype(mx.bfloat16)
    nn.quantize(sw, group_size=group, bits=bits)
    se = SwitchGLU(D, H, 1)
    se.set_dtype(mx.bfloat16)
    nn.quantize(se, group_size=group, bits=bits)
    mx.eval(sw.parameters(), se.parameters())
    x = mx.random.normal((ROWS, D)).astype(mx.bfloat16)
    logits = mx.random.normal((ROWS, E)).astype(mx.float32)

    # shared expert projections are [1, ...] stacks in a SwitchGLU: the kernel wants plain 2-D linears
    class Lin:
        def __init__(self, m):
            self.weight, self.scales, self.biases = (
                m.weight[0],
                m.scales[0],
                m.biases[0],
            )
            self.bits, self.group_size = m.bits, m.group_size

    shared = (Lin(se.gate_proj), Lin(se.up_proj))
    sdown = Lin(se.down_proj)
    want_act, want_pick, want_w = ex.expert_gateup(
        x, logits, K, E, sw.gate_proj, sw.up_proj, shared=shared
    )
    ids = np.asarray(ex.picks(logits, K))
    assert np.array_equal(ids, np.asarray(want_pick))
    # an arena holding the picked experts (plus others) in a scrambled slot order
    r = np.random.RandomState(1)
    have = sorted(set(ids.reshape(-1).tolist()) | set(r.permutation(E)[:20].tolist()))
    order = r.permutation(len(have))
    slot_of = {e: int(order[i]) for i, e in enumerate(have)}
    table = np.zeros(E, dtype=np.int32)
    for e, s in slot_of.items():
        table[e] = s
    n = len(have)

    def arena(mod):
        out = {}
        for kind in ("weight", "scales", "biases"):
            full = getattr(mod, kind)
            buf = mx.zeros((n, *full.shape[1:]), dtype=full.dtype)
            idx = mx.array(np.asarray([slot_of[e] for e in have], dtype=np.int32))
            buf[idx] = full[mx.array(np.asarray(have, dtype=np.int32))]
            out[kind] = buf
        return type("A", (), {**out, "bits": mod.bits, "group_size": mod.group_size})()

    ag, au, ad = arena(sw.gate_proj), arena(sw.up_proj), arena(sw.down_proj)
    got_act, got_pick, got_w = ex.expert_gateup(
        x, logits, K, E, ag, au, shared=shared, slots=mx.array(table)
    )
    assert np.array_equal(np.asarray(got_pick), table[ids])
    assert mx.array_equal(want_act, got_act) and mx.array_equal(want_w, got_w)
    want_y = ex.expert_down_y(want_act, want_pick, sw.down_proj, sdown)
    got_y = ex.expert_down_y(got_act, got_pick, ad, sdown)
    assert mx.array_equal(want_y, got_y)


class _Mlp(nn.Module):
    """The attributes tf_hc_forward._moe reads from a Flash-Next sparse block."""

    def __init__(self, switch, gate, sgate, shared, top_k, num_experts):
        super().__init__()
        self.switch_mlp, self.gate, self.shared_expert_gate, self.shared_expert = (
            switch,
            gate,
            sgate,
            shared,
        )
        self.top_k, self.num_experts = top_k, num_experts


def _block(seed=5):
    mx.random.seed(seed)
    sw = SwitchGLU(D, H, E)
    sw.set_dtype(mx.bfloat16)
    nn.quantize(sw, group_size=32, bits=4)
    se = nn.Module()
    for name, (i, o) in {
        "gate_proj": (D, H),
        "up_proj": (D, H),
        "down_proj": (H, D),
    }.items():
        lin = nn.Linear(i, o, bias=False)
        lin.set_dtype(mx.bfloat16)
        setattr(se, name, nn.QuantizedLinear.from_linear(lin, group_size=32, bits=4))
    gate = nn.Linear(D, E, bias=False)
    sgate = nn.Linear(D, 1, bias=False)
    gate.set_dtype(mx.bfloat16)
    sgate.set_dtype(mx.bfloat16)
    mx.eval(sw.parameters(), se.parameters(), gate.parameters(), sgate.parameters())
    return sw, _Mlp(sw, gate, sgate, se, K, E)


def test_streamed_moe_chunks_rows_and_equals_resident(tmp_path):
    from yunshu_engine import expert_stream as es
    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward as hc

    rows = 8
    sw, resident = _block()
    flat = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        for kind in ("weight", "scales", "biases"):
            flat[f"model.layers.0.mlp.switch_mlp.{proj}.{kind}"] = getattr(
                getattr(sw, proj), kind
            )
    mx.save_safetensors(str(tmp_path / "model.safetensors"), flat)
    _, streamed = _block()
    wrapper = nn.Module()
    layer = nn.Module()
    layer.mlp = streamed
    wrapper.layers = [layer]
    arenas = es.attach(
        wrapper, tmp_path, K + 2
    )  # 6 slots: 8 rows x 4 picks cannot fit at once
    x = mx.random.normal((rows, D)).astype(mx.bfloat16)
    want = hc._moe(resident, x)
    got = hc._moe(streamed, x)
    assert want[0] == got[0] == "grouped"
    for a, b in zip(want[1], got[1], strict=False):
        assert mx.array_equal(a, b)
    assert arenas[0].evictions > 0  # it really ran in several chunks


def test_chunks_never_exceed_the_slots_and_cover_every_row(tmp_path):
    from yunshu_engine import expert_stream as es

    sw, _ = _block()
    flat = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        for kind in ("weight", "scales", "biases"):
            flat[f"model.layers.0.mlp.switch_mlp.{proj}.{kind}"] = getattr(
                getattr(sw, proj), kind
            )
    mx.save_safetensors(str(tmp_path / "model.safetensors"), flat)
    _, streamed = _block()
    wrapper = nn.Module()
    layer = nn.Module()
    layer.mlp = streamed
    wrapper.layers = [layer]
    arena = es.attach(wrapper, tmp_path, K)[0]
    r = np.random.RandomState(2)
    picks = mx.array(
        np.stack([r.permutation(E)[:K] for _ in range(9)]).astype(np.uint32)
    )
    seen = []
    for lo, hi in arena.chunks(picks):
        union = {int(e) for e in np.asarray(picks)[lo:hi].reshape(-1)}
        assert len(union) <= arena.slots and all(e in arena.slot_of for e in union)
        seen.append((lo, hi))
        arena.reads(
            mx.zeros((1,))
        )  # the consumer's contract: register each chunk's result
    assert (
        seen[0][0] == 0
        and seen[-1][1] == 9
        and all(a[1] == b[0] for a, b in zip(seen, seen[1:], strict=False))
    )
