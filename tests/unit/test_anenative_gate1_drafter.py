"""anenative_gate1 picks its drafter by the target, as tfbench's default_drafter does: the 27B DFlash2
drafter only for a target of its hidden size, else the target's own MTP head (2026-11-02: the 27B drafter was
hard-coded for every target)."""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))


def _model(root, hidden, nested=False):
    root.mkdir(parents=True, exist_ok=True)
    cfg = (
        {"text_config": {"hidden_size": hidden}} if nested else {"hidden_size": hidden}
    )
    (root / "config.json").write_text(json.dumps(cfg))
    return str(root)


def test_anenative_gate1_drafter_is_model_matched(tmp_path, monkeypatch):
    """anenative_gate1 set YUNSHU_VLM_DRAFT to the 27B drafter for every target (g)."""
    spec = importlib.util.spec_from_file_location(
        "tfbench_gate1", ROOT / "scripts/research/tfbench.py"
    )
    tfbench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tfbench)
    spec = importlib.util.spec_from_file_location(
        "anenative_gate1_t", ROOT / "scripts/research/anenative_gate1.py"
    )
    gate1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate1)
    drafter = _model(tmp_path / "drafter", 5120)
    monkeypatch.setattr(tfbench, "D", drafter)
    fn = _model(tmp_path / "fn", 2560)
    (tmp_path / "fn" / "config.json").write_text(
        json.dumps({"hidden_size": 2560, "mtp_num_hidden_layers": 1})
    )
    (tmp_path / "fn" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc.weight": "m.safetensors"}})
    )
    monkeypatch.setattr(tfbench, "M", fn)
    assert gate1.arm_drafter(tfbench) == "mtp"
    monkeypatch.setattr(tfbench, "M", _model(tmp_path / "27b", 5120))
    assert gate1.arm_drafter(tfbench) == drafter
