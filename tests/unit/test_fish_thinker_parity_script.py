"""The source-side tensor mapping of scripts/realmodel/check_fish_thinker_parity.py, without MLX."""

import importlib.util
from pathlib import Path

import numpy as np

PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "realmodel"
    / "check_fish_thinker_parity.py"
)
spec = importlib.util.spec_from_file_location("check_fish_thinker_parity", PATH)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class Numpy:
    float32 = np.float32

    @staticmethod
    def split(value, parts, axis):
        return np.split(value, parts, axis=axis)


class Source:
    def under(self, prefix):
        return {
            "input_layernorm.weight": np.zeros(2, np.float16),
            "linear_attn.norm.weight": np.zeros(2, np.float16),
            "mlp.experts.gate_up_proj": np.arange(8).reshape(1, 4, 2),
        }


def test_the_reference_shifts_zero_centred_norms_only_and_splits_experts():
    got = dict(check.reference_layer_weights(Numpy, Source(), 0))
    assert got["input_layernorm.weight"].tolist() == [1, 1]
    assert got["linear_attn.norm.weight"].tolist() == [0, 0]
    assert got["mlp.switch_mlp.gate_proj.weight"].tolist() == [[[0, 1], [2, 3]]]
    assert got["mlp.switch_mlp.up_proj.weight"].tolist() == [[[4, 5], [6, 7]]]


def test_relative_error():
    assert check.relative_error(np.ones(4), np.ones(4)) == 0
    assert check.relative_error(np.zeros(4), np.ones(4)) == 1


def test_the_verdicts():
    assert check.judge_audio(0.001, 0.1, 0.09) == ""
    assert "wrong" in check.judge_audio(0.1, 0.1, 0.1)
    assert "bfloat16" in check.judge_audio(0.001, 0.1, 0.01)
    assert check.judge_layer(0.039, 0.039, 0.0) == ""
    assert "stock" in check.judge_layer(0.039, 0.02, 0.0)
    assert "differs" in check.judge_layer(0.02, 0.02, 0.02)


def test_misses_are_counted_on_text_positions_with_their_margin():
    want = np.array([[3.0, 1.0], [0.0, 5.0], [2.0, 1.9]])
    got = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 2.0]])
    found = check.disagreements(want, got, slots={0})
    assert found["positions"] == 2
    assert found["misses"] == [
        {"position": 2, "reference_margin": 0.1, "reference_top2_gap": 0.1}
    ]
