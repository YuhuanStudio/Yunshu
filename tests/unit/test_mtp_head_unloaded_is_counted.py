"""EN-135: a checkpoint that ships MTP tensors no head format loads is counted and logged, and one prefix definition serves
every reader."""

import json

from yunshu_engine import fallbacks, mtp_checkpoint
from yunshu_engine.round_driver import draftlm, mtp_head


def _ckpt(tmp_path, keys, cfg=None):
    (tmp_path / "config.json").write_text(json.dumps(cfg or {"model_type": "x"}))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "a.safetensors" for k in keys}})
    )
    return str(tmp_path)


def test_one_prefix_definition():
    assert mtp_head._KEY is mtp_checkpoint.MTP_STAGE_KEY
    for key in (
        "mtp.fc.weight",
        "model.mtp.0.x",
        "language_model.mtp.layers.0.w",
        "a.b.mtp.1.w",
    ):
        assert mtp_checkpoint.is_mtp_key(key), key
    assert not mtp_checkpoint.is_mtp_key("model.layers.0.attn.w")


def test_a_shipped_head_nobody_loads_is_counted(tmp_path):
    path = _ckpt(tmp_path, ["model.layers.0.w", "mtp.0.fc.weight"])
    fallbacks.reset()
    draftlm._warn_unloaded_head(path)
    assert fallbacks.counts()["mtp_head_not_loaded"]["count"] == 1


def test_no_head_tensors_or_a_dspark_checkpoint_counts_nothing(tmp_path):
    fallbacks.reset()
    draftlm._warn_unloaded_head(_ckpt(tmp_path, ["model.layers.0.w"]))
    d = tmp_path / "d"
    d.mkdir()
    draftlm._warn_unloaded_head(
        _ckpt(d, ["mtp.0.fc.weight"], {"dspark_target_layer_ids": [1]})
    )
    assert "mtp_head_not_loaded" not in fallbacks.counts()
