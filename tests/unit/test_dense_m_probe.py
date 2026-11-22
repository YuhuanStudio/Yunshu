import importlib.util
import json
import struct
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "dense_m_probe",
    Path(__file__).resolve().parents[2] / "scripts/research/dense_m_probe.py",
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_floor_is_the_start_of_the_equal_tail():
    assert probe.floor_of({1: False, 64: False, 128: True, 192: True}) == 128
    assert probe.floor_of({1: True, 64: False, 128: True, 192: True}) == 128
    assert probe.floor_of({1: True, 64: True}) == 1
    assert probe.floor_of({1: True, 64: False}) is None


def test_probe_ms_covers_the_grid_and_the_chunk():
    ms = probe.probe_ms(2048)
    assert ms[0] == 1 and ms[-1] == 2048
    assert all(m in ms for m in range(64, 2049, 64)) and 100 in ms


def test_dense_shapes_skip_quantized_and_embeddings(tmp_path):
    header = {
        "a.q_proj.weight": {"dtype": "BF16", "shape": [8, 4]},
        "b.up_proj.weight": {"dtype": "U32", "shape": [8, 4]},
        "b.up_proj.scales": {"dtype": "BF16", "shape": [8, 1]},
        "embed_tokens.weight": {"dtype": "BF16", "shape": [100, 4]},
        "n.weight": {"dtype": "BF16", "shape": [4]},
    }
    raw = json.dumps(header).encode()
    (tmp_path / "m.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    assert dict(probe.dense_shapes(tmp_path)) == {(8, 4, "BF16"): 1}
