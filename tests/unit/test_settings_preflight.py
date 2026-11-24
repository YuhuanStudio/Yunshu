"""yunshu-verify checks every YUNSHU_* value on the CPU before a GPU job (2026-11-02: a bad enum value
and the 27B drafter forced on Flash-Next both failed only at server start on the GPU)."""

import json
import sys
from pathlib import Path

import pytest

from tests.support.harness_path import use_harness

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "python"))
use_harness()

from yunshu_verify import abrun  # noqa: E402
from yunshu_verify.gpuq import InfraError  # noqa: E402


def test_bad_setting_values_fail_before_the_gpu():
    with pytest.raises(InfraError, match="YUNSHU_PLE_STORAGE"):
        abrun.check_settings_env(ROOT, {"YUNSHU_PLE_STORAGE": "resident"})
    with pytest.raises(InfraError, match="not a Yunshu setting"):
        abrun.check_settings_env(ROOT, {"YUNSHU_PLE_STORAGEE": "memory"})
    abrun.check_settings_env(ROOT, {"YUNSHU_PLE_STORAGE": "memory", "MLX_X": "1"})


def _mtp(root):
    """Give a fake checkpoint an indexed MTP head."""
    cfg = json.loads((root / "config.json").read_text())
    cfg["mtp_num_hidden_layers"] = 1
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc.weight": "m.safetensors"}})
    )


def test_the_27b_drafter_only_for_a_target_it_fits(tmp_path, monkeypatch):
    import tfbench

    drafter = tmp_path / "drafter"
    drafter.mkdir()
    (drafter / "config.json").write_text(json.dumps({"hidden_size": 5120}))
    monkeypatch.setattr(tfbench, "D", str(drafter))
    big = tmp_path / "27b"
    big.mkdir()
    (big / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 5120}}))
    fn = tmp_path / "fn"
    fn.mkdir()
    (fn / "config.json").write_text(json.dumps({"hidden_size": 2560}))
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps({"hidden_size": 2048}))
    assert tfbench.default_drafter(str(plain)) == "off"  # no MTP head, no drafter
    mode, env = tfbench.spec_request("yunshu", {}, str(plain))
    assert mode == "off" and env["YUNSHU_DRAFT"] == "off"
    _mtp(fn)
    assert tfbench.default_drafter(str(big)) == str(drafter)
    assert tfbench.default_drafter(str(fn)) == "mtp"
    mode, env = tfbench.spec_request("yunshu", {}, str(fn))
    assert mode == "mtp" and env["YUNSHU_DRAFT"] == "mtp"
