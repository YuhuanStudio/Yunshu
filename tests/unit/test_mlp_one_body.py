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
    monkeypatch.setattr(blocks_mlp, "_swiglu", lambda: _silu_gate)  # the family's provider is not this test's subject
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
    assert src.count("mlp.gate_proj") == 1, "a second gate / up / down body appeared: route it through _gated"


def test_each_form_only_chooses_its_projection_route():
    """rows passes the row-exact ``linear`` straight through, packed projects per segment (``_project`` with spans / lane), native
    calls the module: the replaced twin-body test (test_dense_mlp_forms_differ) pinned that the texts differ, this pins the routes."""
    import ast

    text = inspect.getsource(blocks_mlp)
    forms = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.ClassDef) and node.name in ("DenseMLP", "GegluDense"):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in ("rows", "packed", "native"):
                    forms[(node.name, item.name)] = ast.get_source_segment(text, item) or ""
    for cls in ("DenseMLP", "GegluDense"):
        assert "_gated(self.mlp," in forms[(cls, "rows")] and ", linear, x)" in forms[(cls, "rows")]
        assert "_project(m, t, spans, lane)" in forms[(cls, "packed")]
        assert "_direct, x)" in forms[(cls, "native")]
