"""Shared helpers of test_expert_stream.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import SwitchGLU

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
