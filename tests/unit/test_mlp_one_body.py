"""The dense MLP blocks run ONE gated feed-forward body (``mlp._gated``): native, packed and rows are the same call with a
different projection route (F12 audit, DenseMLP / GegluDense twins)."""

import inspect
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from yunshu_engine.blocks import mlp as blocks_mlp  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _module():
    mx.random.seed(2)
    return SimpleNamespace(
        gate_proj=nn.Linear(16, 32, bias=False),
        up_proj=nn.Linear(16, 32, bias=False),
        down_proj=nn.Linear(32, 16, bias=False),
    )


def _silu_gate(gate, up):
    return nn.silu(gate) * up


@pytest.mark.parametrize("cls", [blocks_mlp.DenseMLP, blocks_mlp.GegluDense])
def test_native_packed_and_rows_are_the_same_computation(cls, monkeypatch):
    monkeypatch.setattr(
        blocks_mlp, "_swiglu", lambda: _silu_gate
    )  # the family's provider is not this test's subject
    monkeypatch.setattr(blocks_mlp, "get_swiglu", lambda: _silu_gate)
    module = _module()
    block = cls(module)
    x = mx.random.normal((1, 6, 16))
    ref = block.native(x)
    packed = block.packed(x, [(0, 6)], [False])
    rows = block.rows(x.reshape(6, 16), lambda m, t: m(t)).reshape(1, 6, 16)
    mx.eval(ref, packed, rows)
    assert mx.allclose(ref, packed, atol=1e-5).item()
    assert mx.array_equal(ref, rows).item()


def test_one_body_in_the_source():
    src = inspect.getsource(blocks_mlp)
    assert src.count("mlp.gate_proj") == 1, (
        "a second gate / up / down body appeared: route it through _gated"
    )


@pytest.mark.parametrize("cls", [blocks_mlp.DenseMLP, blocks_mlp.GegluDense])
def test_each_form_only_chooses_its_projection_route(cls, monkeypatch):
    """rows passes the row-exact ``linear`` straight through, packed projects per segment (``_project`` with spans / lane: a
    lane projection takes its ``prefill`` for a long segment, a short one the call), native calls the module itself; the three run
    gate, up, down once each."""
    monkeypatch.setattr(blocks_mlp, "_swiglu", lambda: _silu_gate)
    monkeypatch.setattr(blocks_mlp, "get_swiglu", lambda: _silu_gate)
    monkeypatch.setattr(blocks_mlp, "_geglu_of", lambda mlp: _silu_gate)
    log = []

    class Proj:
        def __init__(self, name, lin):
            self.name, self.lin = name, lin

        def __call__(self, x):
            log.append(("call", self.name))
            return self.lin(x)

        def prefill(self, parts):
            log.append(("prefill", self.name))
            return [self.lin(p) for p in parts]

    base = _module()
    module = SimpleNamespace(
        **{n: Proj(n, getattr(base, f"{n}_proj")) for n in ("gate", "up", "down")}
    )
    module.gate_proj, module.up_proj, module.down_proj = (
        module.gate,
        module.up,
        module.down,
    )
    block = cls(module)
    x = mx.random.normal((1, 6, 16))

    block.native(x)
    assert log == [("call", "gate"), ("call", "up"), ("call", "down")]

    log.clear()
    seen = []
    block.rows(x.reshape(6, 16), lambda m, t: seen.append(m.name) or m.lin(t))
    assert (
        seen == ["gate", "up", "down"] and log == []
    )  # the linear, never the module's own call

    log.clear()
    block.packed(
        x, [(0, 3), (3, 6)], [False, False]
    )  # long segments: every projection's lane prefill
    assert log == [("prefill", "gate"), ("prefill", "up"), ("prefill", "down")]

    log.clear()
    block.packed(
        x, [(0, 3), (3, 6)], [True, True]
    )  # short segments: the plain call, one per segment
    assert log == [("call", n) for n in ("gate",) * 2 + ("up",) * 2 + ("down",) * 2]
