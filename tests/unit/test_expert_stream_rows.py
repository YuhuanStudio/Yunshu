"""Rows evaluated together through a streamed switch give each row the same bits as the row alone and as the resident switch."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.switch_layers import SwitchGLU

from yunshu_engine import expert_stream as es

E, D, H, K = 16, 64, 64, 4


class Layer(nn.Module):
    def __init__(self, switch):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.switch_mlp = switch


class Model(nn.Module):
    def __init__(self, switch):
        super().__init__()
        self.layers = [Layer(switch)]


def _build(tmp_path, bits=4):
    mx.random.seed(7)
    sw = SwitchGLU(D, H, E)
    nn.quantize(sw, group_size=64, bits=bits)
    mx.eval(sw.parameters())
    flat = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        mod = getattr(sw, proj)
        for kind in ("weight", "scales", "biases"):
            flat[f"model.layers.0.mlp.switch_mlp.{proj}.{kind}"] = getattr(mod, kind)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), flat)
    return sw


def _build_streamed(tmp_path):
    # a second copy with identical parameters whose stacked weights stand in for the lazily loaded ones
    mx.random.seed(7)
    sw = SwitchGLU(D, H, E)
    nn.quantize(sw, group_size=64, bits=4)
    mx.eval(sw.parameters())
    return sw


def _routes(t, seed):
    r = np.random.RandomState(seed)
    return mx.array(
        np.stack([r.permutation(E)[:K] for _ in range(t)]).astype(np.uint32)
    )


def _streamed(tmp_path, slots):
    """A fresh streamed switch with a fresh arena (no routing profile, so no seeding traffic)."""
    streamed = _build_streamed(tmp_path)
    arena = es.attach(Model(streamed), tmp_path, slots, profile=None)[0]
    return es.StreamedSwitch(streamed, arena), arena


@pytest.mark.parametrize("slots", [4, 8, 16])
@pytest.mark.parametrize("rows", [2, 3, 4])
def test_rows_together_equal_rows_alone_and_resident(tmp_path, slots, rows):
    resident = _build(tmp_path)
    together, _ = _streamed(tmp_path, slots)
    for step in range(3):
        x = mx.random.normal((1, rows, D)).astype(mx.bfloat16)
        inds = _routes(rows, 100 * step + rows)[None]
        want = resident(x, inds)
        got = together(x, inds)
        solo = []
        for r in range(rows):
            alone, _ = _streamed(
                tmp_path, slots
            )  # fresh arena state for every solo row
            solo.append(alone(x[:, r : r + 1], inds[:, r : r + 1]))
        solo = mx.concatenate(solo, axis=1)
        mx.eval(want, got, solo)
        assert mx.array_equal(want, got), (
            f"resident vs together: slots={slots} rows={rows} step={step}"
        )
        assert mx.array_equal(solo, got), (
            f"solo vs together: slots={slots} rows={rows} step={step}"
        )


def test_union_larger_than_arena_takes_staged_path_and_matches(tmp_path, monkeypatch):
    resident = _build(tmp_path)
    switch, arena = _streamed(tmp_path, 4)
    staged = []
    real = es.StreamedSwitch._staged
    monkeypatch.setattr(
        es.StreamedSwitch,
        "_staged",
        lambda self, x, inds, d: staged.append(len(d)) or real(self, x, inds, d),
    )
    for step in range(3):
        x = mx.random.normal((1, 4, D)).astype(mx.bfloat16)
        inds = _routes(4, 500 + step)[None]
        want = resident(x, inds)
        got = switch(x, inds)  # must not raise
        mx.eval(want, got)
        assert mx.array_equal(want, got), f"step={step}"
    assert staged and all(n > 4 for n in staged)


def test_hits_plus_misses_equal_distinct_experts_per_call(tmp_path, monkeypatch):
    resident = _build(tmp_path)
    switch, arena = _streamed(tmp_path, 8)
    per_call = []  # distinct experts of each call, counted on the path that served it (ensure or staged stack)
    real_ensure, real_stack = arena.ensure, arena.stack

    def counting_ensure(wanted):
        per_call.append(("ensure", len(wanted)))
        return real_ensure(wanted)

    def counting_stack(distinct):
        per_call.append(("stack", len(distinct)))
        return real_stack(distinct)

    monkeypatch.setattr(arena, "ensure", counting_ensure)
    monkeypatch.setattr(arena, "stack", counting_stack)
    for step, rows in enumerate((1, 2, 3, 2, 1, 2, 3, 1)):
        x = mx.random.normal((1, rows, D)).astype(mx.bfloat16)
        inds = _routes(rows, 900 + step)[None]
        want = resident(x, inds)
        got = switch(x, inds)
        mx.eval(want, got)
        assert mx.array_equal(want, got), f"step={step} rows={rows}"
    assert len(per_call) == 8
    assert {kind for kind, _ in per_call} == {
        "ensure",
        "stack",
    }  # both paths were exercised
    assert arena.hits + arena.misses == sum(n for _, n in per_call)
    assert arena.misses > 0 and arena.hits > 0
