import json
import struct

from scripts.research.row_exact_shape_probe import enumerate_layouts


def _shard(path, tensors):
    head = {
        k: {"dtype": "U8", "shape": list(v), "data_offsets": [0, 0]}
        for k, v in tensors.items()
    }
    raw = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def test_enumerate_layouts_reads_per_module_overrides(tmp_path):
    cfg = {
        "quantization": {
            "group_size": 64,
            "bits": 2,
            "mode": "affine",
            "a.proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    _shard(
        tmp_path / "m.safetensors",
        {
            "a.proj.scales": (1024, 128),
            "b.proj.scales": (512, 16),
            "b.sw.scales": (4, 512, 16),
            "a.proj.weight": (1024, 1024),
        },
    )
    got = enumerate_layouts(tmp_path)
    assert got == {
        ("mxfp8", 8, 32, 1024, 128 * 32): 1,
        ("affine", 2, 64, 512, 16 * 64): 1,
    }
