"""CPU checks of the raw-layout NAX script's helpers and of the kernel module's eligibility rules."""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path

import pytest

_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "nax_raw_check.py"
)
_spec = importlib.util.spec_from_file_location("nax_raw_check", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _write(tmp_path: Path, header: dict, quant: dict) -> str:
    (tmp_path / "config.json").write_text(json.dumps({"quantization": quant}))
    raw = json.dumps(header).encode()
    (tmp_path / "m.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    return str(tmp_path)


def test_shapes_come_from_the_headers_and_the_per_module_quantization(tmp_path) -> None:
    header = {
        "model.layers.0.self_attn.q_proj.weight": {
            "shape": [2048, 640],
            "dtype": "U32",
        },  # 8-bit, K 2560
        "model.layers.0.self_attn.q_proj.scales": {"shape": [2048, 40]},
        "model.layers.1.self_attn.q_proj.weight": {
            "shape": [2048, 640],
            "dtype": "U32",
        },
        "model.layers.1.self_attn.q_proj.scales": {"shape": [2048, 40]},
        "model.layers.0.mlp.switch_mlp.up_proj.weight": {
            "shape": [512, 64],
            "dtype": "U32",
        },
        "model.layers.0.mlp.switch_mlp.up_proj.scales": {"shape": [512, 4]},
        "lm_head.weight": {"shape": [9, 9], "dtype": "U32"},
    }
    quant = {
        "bits": 2,
        "group_size": 64,
        "model.layers.0.self_attn.q_proj": {"bits": 8, "group_size": 64},
        "model.layers.1.self_attn.q_proj": {"bits": 8, "group_size": 64},
    }
    counts = mod.shapes_of(_write(tmp_path, header, quant))
    assert dict(counts) == {
        (2048, 2560, 8, 64): 2
    }  # the expert bank and the head are not dense projections


def test_tflops_is_two_m_n_k_over_time() -> None:
    assert mod.tflops(1000, 1000, 1000, 2.0) == pytest.approx(1.0)


def test_eligibility_follows_the_fixed_tile(monkeypatch) -> None:
    pytest.importorskip("mlx.core")
    from yunshu_engine.kernels import nax_prefill, nax_raw

    monkeypatch.setattr(nax_prefill, "enabled", lambda: True)
    assert nax_raw.eligible(512, 2560, 2048, 8, 64)
    assert nax_raw.eligible(1, 2560, 320, 8, 64)  # any M: the tail is padded
    assert nax_raw.eligible(512, 2560, 640, 8, 128)  # group 128
    assert not nax_raw.eligible(512, 2560, 4, 8, 64)  # narrower than a fragment
    assert not nax_raw.eligible(
        512, 2500, 2048, 8, 64
    )  # K not a multiple of the K tile
    assert not nax_raw.eligible(512, 2560, 2048, 7, 64)
    assert not nax_raw.eligible(0, 2560, 2048, 8, 64)
    monkeypatch.setattr(nax_prefill, "enabled", lambda: False)
    assert not nax_raw.eligible(512, 2560, 2048, 8, 64)


def test_the_tile_follows_the_shape_and_never_the_row_count() -> None:
    import inspect

    pytest.importorskip("mlx.core")
    from yunshu_engine.kernels import nax_raw

    assert "m" not in inspect.signature(nax_raw.config_for).parameters
    assert nax_raw.config_for(320, 10240, 8, 64) == (
        128,
        64,
        2,
        2,
    )  # the hyper-connection down projection
    assert nax_raw.config_for(640, 2560, 8, 128) == (128, 64, 2, 2)
    assert nax_raw.config_for(10240, 2560, 8, 64) == (128, 64, 2, 2)
    assert nax_raw.config_for(48, 2560, 8, 64) == (
        64,
        64,
        2,
        2,
    )  # a few GFLOP: the plain tile
    # tiles the sweep found wrong (relative error ~1 against stock) are never chosen
    for n in (16, 48, 255, 256, 320, 2560, 12288):
        assert nax_raw.config_for(n, 2560, 8, 64) not in (
            (64, 32, 2, 2),
            (64, 64, 1, 4),
        )
