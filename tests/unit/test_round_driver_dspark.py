"""DSpark head of a DeepSeek-V4-Flash checkpoint: detection and quantization mapping (no weights)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.arch.deepseek import dspark  # noqa: E402


def _ckpt(tmp_path, taps=(40, 41, 42), stages=(0, 1, 2), extra_keys=()):
    cfg = {
        "model_type": "deepseek_v4",
        "hidden_size": 4096,
        "quantization": {
            "group_size": 128,
            "bits": 2,
            "mode": "affine",
            "model.layers.0.attn.wkv": {"bits": 8, "group_size": 64, "mode": "affine"},
            "mtp.1.attn.wkv": {"bits": 6, "group_size": 128, "mode": "affine"},
            "mtp.2.ffn.switch_mlp.up_proj": {
                "bits": 3,
                "group_size": 128,
                "mode": "affine",
            },
        },
    }
    if taps:
        cfg["dspark_target_layer_ids"] = list(taps)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    wm = {"model.layers.0.attn.wkv.weight": "a.safetensors"}
    for n in stages:
        wm[f"mtp.{n}.attn.wkv.weight"] = "b.safetensors"
    for k in extra_keys:
        wm[k] = "b.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wm})
    )
    return str(tmp_path)


def test_detects_a_dspark_checkpoint_and_counts_its_stages(tmp_path):
    found = dspark.detect(_ckpt(tmp_path))
    assert found is not None and found["stages"] == 3


def test_a_checkpoint_without_dspark_config_or_with_a_gap_is_not_one(tmp_path):
    assert dspark.detect(_ckpt(tmp_path, taps=())) is None
    gap = tmp_path / "gap"
    gap.mkdir()
    assert dspark.detect(_ckpt(gap, stages=(0, 2))) is None
    assert dspark.detect(str(tmp_path / "missing")) is None


def test_quantization_table_maps_checkpoint_names_to_the_drafter(tmp_path):
    found = dspark.detect(_ckpt(tmp_path))
    table = dspark._quant_table(found["config"], found["stages"])
    assert table["stages.1.attn.wkv"]["bits"] == 6
    assert table["stages.2.ffn.switch_mlp.up_proj"]["bits"] == 3
    assert not any(k.startswith("model.") for k in table)


def test_the_head_setting_is_registered_and_off_by_default():
    from yunshu_engine import settings

    assert settings.get("YUNSHU_GENERIC_HEAD") == "off"


def test_a_requested_drafter_that_fails_to_load_fails_the_model_load(tmp_path):
    pytest.importorskip("mlx.core")
    from yunshu_engine.round_driver.draftlm import build_row_drafters

    with pytest.raises(RuntimeError, match="draft model requested"):
        build_row_drafters(object(), str(tmp_path), str(tmp_path / "missing"), None)
    with pytest.raises(RuntimeError, match="assistant drafter requested"):
        build_row_drafters(object(), str(tmp_path), None, str(tmp_path / "missing"))
    _ckpt(tmp_path)
    with pytest.raises(RuntimeError, match="DSpark head requested"):
        build_row_drafters(object(), str(tmp_path), None, None, checkpoint_head=True)


def test_the_head_is_built_from_the_checkpoint_taps_not_the_default_width(tmp_path):
    pytest.importorskip("mlx_vlm")
    from mlx_vlm.speculative.drafters.deepseek_v4_dspark import ModelConfig

    cfg = {
        "model_type": "deepseek_v4",
        "dspark_target_layer_ids": [40, 41, 42],
        "dspark_block_size": 5,
        "dspark_noise_token_id": 7,
        "dspark_markov_rank": 256,
    }
    draft = ModelConfig.from_dict(dspark.draft_config_dict(cfg, 3))
    assert draft.target_layer_ids == [40, 41, 42]
    assert draft.mask_token_id == 7 and draft.proposal_length == 5


def _write_shard(path, tensors):
    import struct

    header, off = {}, 0
    for name, nbytes in tensors.items():
        header[name] = {
            "dtype": "U8",
            "shape": [nbytes],
            "data_offsets": [off, off + nbytes],
        }
        off += nbytes
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(off))


def test_head_bytes_count_only_mtp_tensors_and_a_head_that_does_not_fit_is_refused(
    tmp_path,
):
    root = _ckpt(tmp_path)
    _write_shard(
        tmp_path / "b.safetensors",
        {"mtp.0.attn.wkv.weight": 1000, "mtp.1.attn.wkv.weight": 500},
    )
    found = dspark.detect(root)
    assert dspark.head_bytes(root, found["index"]) == 1500
    with pytest.raises(MemoryError, match="would swap"):
        dspark.DSparkHead.load(root, object(), room_bytes=1499)
