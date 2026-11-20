"""The header pattern table of a real checkpoint: folding, counts, layer ranges and the text rendering (no MLX)."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import tinyckpt_headers as h  # noqa: E402


def write_header(path: Path, tensors: dict) -> None:
    hdr = {
        k: {"dtype": dt, "shape": sh, "data_offsets": [0, 0]}
        for k, (dt, sh) in tensors.items()
    }
    raw = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _fake_tensors() -> dict:
    t: dict = {"lm_head.weight": ("BF16", [64, 32])}
    for layer in range(4):
        for e in range(2):
            t[f"language_model.model.layers.{layer}.mlp.experts.{e}.weight"] = (
                "U32",
                [16, 8],
            )
        for s in range(3):
            t[
                f"language_model.model.layers.{layer}.ple.ple_embedding.ngram_embedding.shards.{s}.weight"
            ] = ("U32", [500, 20])
    for b in range(2):
        t[f"vision_tower.blocks.{b}.attn.qkv.weight"] = ("BF16", [96, 32])
    return t


def test_fold_replaces_each_index_with_a_placeholder():
    assert (
        h.fold("language_model.model.layers.12.mlp.experts.7.weight")
        == "language_model.model.layers.N.mlp.experts.*.weight"
    )
    assert h.fold(
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.97.weight"
    ) == (
        "language_model.model.layers.N.ple.ple_embedding.ngram_embedding.shards.*.weight"
    )
    assert (
        h.fold("vision_tower.blocks.3.attn.qkv.weight")
        == "vision_tower.blocks.N.attn.qkv.weight"
    )
    assert h.fold("lm_head.weight") == "lm_head.weight"


def test_patterns_count_dtype_shape_and_layers(tmp_path):
    write_header(tmp_path / "model.safetensors", _fake_tensors())
    rows = {r["pattern"]: r for r in h.patterns(tmp_path)}

    experts = rows["language_model.model.layers.N.mlp.experts.*.weight"]
    assert experts["count"] == 8
    assert experts["dtype"] == "U32" and experts["shape"] == [16, 8]
    assert experts["layers"] == [0, 1, 2, 3]

    shards = rows[
        "language_model.model.layers.N.ple.ple_embedding.ngram_embedding.shards.*.weight"
    ]
    assert shards["count"] == 12
    assert shards["layers"] == [0, 1, 2, 3]

    blocks = rows["vision_tower.blocks.N.attn.qkv.weight"]
    assert (
        blocks["count"] == 2
        and blocks["dtype"] == "BF16"
        and blocks["shape"] == [96, 32]
    )
    assert blocks["layers"] == []

    head = rows["lm_head.weight"]
    assert head["count"] == 1 and head["layers"] == []


def test_render_one_line_per_pattern_with_layer_ranges(tmp_path):
    write_header(tmp_path / "model.safetensors", _fake_tensors())
    lines = h.render(h.patterns(tmp_path)).splitlines()
    assert len(lines) == 4
    assert (
        "language_model.model.layers.N.mlp.experts.*.weight x8 U32 [16, 8] layers=0-3"
        in lines
    )
    assert "lm_head.weight x1 BF16 [64, 32] layers=-" in lines
    assert "vision_tower.blocks.N.attn.qkv.weight x2 BF16 [96, 32] layers=-" in lines


def test_layer_ranges_compress_gaps():
    rows = [
        {
            "pattern": "p",
            "count": 3,
            "dtype": "BF16",
            "shape": [1],
            "layers": [0, 1, 2, 5, 7, 8],
        }
    ]
    assert h.render(rows) == "p x3 BF16 [1] layers=0-2,5,7-8\n"


def test_main_prints_the_table(tmp_path, capsys):
    write_header(tmp_path / "model.safetensors", _fake_tensors())
    assert h.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out == h.render(h.patterns(tmp_path))


def test_empty_directory_prints_nothing(tmp_path, capsys):
    assert h.main([str(tmp_path)]) == 0
    assert capsys.readouterr().out == ""
