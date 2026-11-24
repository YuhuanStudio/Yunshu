"""The NAX census script reads checkpoint headers and applies the serving code's own eligibility predicates (CPU, no weights)."""

import importlib.util
import json
import struct
import sys
from pathlib import Path

import pytest

from tests.support.harness_path import harness_path

pytest.importorskip("mlx.core")

SCRIPT = harness_path() / "nax_census.py"


def _load():
    spec = importlib.util.spec_from_file_location("nax_census", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    sys.modules["nax_census"] = m
    spec.loader.exec_module(m)
    return m


def _write(dirpath: Path, tensors: dict, cfg: dict):
    head = {
        n: {"dtype": dt, "shape": list(sh), "data_offsets": [0, 0]}
        for n, (dt, sh) in tensors.items()
    }
    raw = json.dumps(head).encode()
    (dirpath / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    (dirpath / "config.json").write_text(json.dumps(cfg))


def _quant(prefix, n, k, bits=4):
    return {
        f"{prefix}.weight": ("U32", (n, k * bits // 32)),
        f"{prefix}.scales": ("BF16", (n, k // 64)),
        f"{prefix}.biases": ("BF16", (n, k // 64)),
    }


def test_eligibility_follows_the_serving_predicates(tmp_path):
    m = _load()
    ok, why = m.lane_eligible(4, 64, "affine", 4096, 5120, True, "BF16")
    assert ok and why == "tiled"
    ok, _ = m.lane_eligible(4, 64, "affine", 48, 5120, True, "BF16")
    assert ok  # narrow N is still a lane projection (untiled)
    assert not m.lane_eligible(4, 64, "mxfp4", 4096, 5120, True, "BF16")[0]
    assert not m.lane_eligible(4, 64, "affine", 4096, 5120, False, "BF16")[0]
    assert not m.lane_eligible(4, 64, "affine", 4096, 5120, True, "F16")[0]
    assert not m.lane_eligible(7, 64, "affine", 4096, 5120, True, "BF16")[0]
    assert not m.lane_eligible(4, 64, "affine", 4096, 5100, True, "BF16")[0]


def test_census_groups_regions_roles_and_formats(tmp_path):
    m = _load()
    t = {}
    t.update(_quant("language_model.model.layers.0.self_attn.q_proj", 8192, 5120))
    t.update(_quant("language_model.model.layers.0.mlp.down_proj", 5120, 17408))
    t["language_model.model.layers.0.mlp.switch_mlp.up_proj.weight"] = (
        "U32",
        (8, 512, 128),
    )
    t["language_model.model.layers.0.mlp.switch_mlp.up_proj.scales"] = (
        "BF16",
        (8, 512, 32),
    )
    t["language_model.model.layers.0.mlp.switch_mlp.up_proj.biases"] = (
        "BF16",
        (8, 512, 32),
    )
    t["vision_tower.blocks.0.attn.qkv.weight"] = ("BF16", (3456, 1152))
    t.update(_quant("language_model.lm_head", 248320, 5120))
    t["language_model.model.embed_tokens.weight"] = ("BF16", (248320, 5120))
    _write(
        tmp_path, t, {"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}}
    )
    rows = {(r["region"], r["role"], r["kind"]): r for r in m.census("toy", tmp_path)}
    assert rows[("decoder", "q_proj", "quantized linear")]["eligible"] == 1
    assert rows[("decoder", "expert up_proj", "quantized 3-D experts")]["eligible"] == 0
    assert rows[("vision/audio tower", "qkv", "float BF16 linear")]["eligible"] == 0
    assert rows[("lm_head", "lm_head", "quantized linear")]["eligible"] == 1
    assert ("embedding", "embed_tokens", "float BF16 embedding") in rows
    down = rows[("decoder", "down_proj", "quantized linear")]
    assert sum(down["prefill2048"].values()) == 1


def test_per_layer_bits_override_the_default(tmp_path):
    m = _load()
    t = _quant("language_model.model.layers.0.linear_attn.in_proj_a", 48, 5120, bits=5)
    _write(
        tmp_path,
        t,
        {
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                "language_model.model.layers.0.linear_attn.in_proj_a": {
                    "bits": 5,
                    "group_size": 64,
                    "mode": "affine",
                },
            }
        },
    )
    (row,) = m.census("toy", tmp_path)
    assert row["bits"] == [5] and row["eligible"] == 1


def test_asking_for_a_route_leaves_the_process_nax_switch_alone():
    """The census asks for routes as on an M5; the leaked switch made every later prefill in the worker use NAX
    (test_round_driver_int8 and the APC hit == cold test failed only after this file in a worker)."""
    from yunshu_engine.kernels import nax_prefill

    m = _load()
    before = nax_prefill._enabled
    m.prefill_kernel(4, 64, 4096, 5120, 128)
    assert nax_prefill._enabled == before
