"""The MTP lane and the shared SwiGLU reach the shared code through providers, not family imports."""

import ast
from pathlib import Path

import pytest

from yunshu_engine.arch.manifest import LoadHooks
from yunshu_engine.blocks import mlp as shared_mlp

ROOT = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
# serving_kernels still imports the shared omlx kernels through arch.qwen35.kernels until the omlx move; its MTP lane is the seam here
GUARDED = {
    ROOT / "serving_kernels.py": ("yunshu_engine.arch.qwen35.mtp_lane",),
    ROOT / "blocks" / "mlp.py": ("yunshu_engine.arch.qwen35", "mlx_vlm.models.qwen3_5"),
}


def _isolate_swiglu(monkeypatch):
    # setitem records the key's absence, so the undo removes whatever a test registers
    monkeypatch.setitem(shared_mlp._PROVIDERS, "swiglu", None)
    monkeypatch.delitem(shared_mlp._PROVIDERS, "swiglu")


def test_get_swiglu_raises_until_registered(monkeypatch):
    _isolate_swiglu(monkeypatch)
    with pytest.raises(RuntimeError, match="no swiglu provider registered"):
        shared_mlp.get_swiglu()


def test_get_swiglu_returns_the_registered_function(monkeypatch):
    _isolate_swiglu(monkeypatch)

    def fn(gate, up):
        return gate

    shared_mlp.register_swiglu(fn)
    assert shared_mlp.get_swiglu() is fn


def test_registering_shared_providers_does_not_import_the_qwen35_swiglu(monkeypatch):
    """A text load of a family that never runs the packed dense MLP must not need the
    qwen3_5 language module: its import happens at the first swiglu call."""
    import sys

    _isolate_swiglu(monkeypatch)
    # a None entry makes any import of the module raise ImportError
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.qwen3_5.language", None)
    LoadHooks().register_shared_providers()
    assert callable(shared_mlp.get_swiglu())


def test_default_mtp_lane_configuration_is_a_noop():
    kernels: dict = {}
    assert LoadHooks().configure_mtp_lane(None, None, kernels, None) is None
    assert kernels == {}


@pytest.mark.parametrize("path", list(GUARDED), ids=lambda p: p.name)
def test_no_family_import_in_shared_module(path):
    tree = ast.parse(path.read_text())
    bad = []
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        bad += [n for n in names if n.startswith(GUARDED[path])]
    assert bad == [], f"{path.name} imports a family module: {bad}"
