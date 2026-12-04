"""Qwen4 family detection and patch targets follow QWEN4_MODEL_TYPES (a renamed release needs one line)."""

import re
import sys
import types
from pathlib import Path

import pytest

from yunshu_engine.arch.qwen4 import family as fam
from yunshu_engine.exceptions import UnregisteredArchitectureError


@pytest.fixture
def renamed(monkeypatch):
    monkeypatch.setattr(
        fam, "QWEN4_MODEL_TYPES", ("qwen4_exp", "qwen4_moe", "qwen4_zzz")
    )


def test_preview_and_unknown():
    assert fam.is_qwen4_family({"model_type": "qwen4_exp"})
    assert fam.is_qwen4_family({"model_type": "qwen4_moe"})
    assert not fam.is_qwen4_family({"model_type": "qwen4_zzz"})
    assert not fam.is_qwen4_family({"model_type": "qwen3_5"})
    assert not fam.is_qwen4_family({})
    assert not fam.is_qwen4_family(None)


def test_text_config_type_accepted(renamed):
    assert fam.is_qwen4_family(
        {"model_type": "x", "text_config": {"model_type": "qwen4_moe"}}
    )
    assert not fam.is_qwen4_family(
        {"model_type": "x", "text_config": {"model_type": "y"}}
    )


def _pack(tmp_path, model_type):
    import json

    from yunshu_engine.arch.qwen4.ple_ssd import PLE_MARKER

    # a real safetensors header: ple_ssd reads the PLE tensors' dtypes to tell the table layout
    header = json.dumps(
        {
            "mtp.fc.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            f"a{PLE_MARKER}b": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
        }
    ).encode()
    (tmp_path / "shard.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header + b"\0" * 4
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "mtp.fc.weight": "shard.safetensors",
                    f"a{PLE_MARKER}b": "shard.safetensors",
                }
            }
        )
    )
    config = {
        "model_type": model_type,
        "text_config": {"mtp_num_hidden_layers": 1},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return config


def test_renamed_engages_mtp_and_ple_gates(renamed, tmp_path, monkeypatch):
    from yunshu_engine import mtp_checkpoint as mlxvlm_mtp
    from yunshu_engine.arch.qwen4 import ple_ssd

    monkeypatch.setattr(ple_ssd, "manifest_for", lambda p: tmp_path / "m.json")
    monkeypatch.setattr(ple_ssd, "resident_fit", lambda path, config: (False, "test"))
    config = _pack(tmp_path, "qwen4_moe")
    assert mlxvlm_mtp.is_mtp_capable(str(tmp_path))
    assert ple_ssd.external_ple(config, tmp_path) is True
    assert fam.is_qwen4_module_name("mlx_vlm.models.qwen4_exp.language")
    assert not fam.is_qwen4_module_name("mlx_vlm.models.qwen5.language")


def test_unknown_type_engages_no_gate(tmp_path, monkeypatch):
    from yunshu_engine import mtp_checkpoint as mlxvlm_mtp
    from yunshu_engine.arch.qwen4 import ple_ssd

    monkeypatch.setattr(ple_ssd, "manifest_for", lambda p: tmp_path / "m.json")
    config = _pack(tmp_path, "qwen4_zzz")
    assert not mlxvlm_mtp.is_mtp_capable(str(tmp_path))
    assert ple_ssd.external_ple(config, tmp_path) is False


def test_preview_type_still_engages(tmp_path, monkeypatch):
    from yunshu_engine import mtp_checkpoint as mlxvlm_mtp

    _pack(tmp_path, "qwen4_exp")
    assert mlxvlm_mtp.is_mtp_capable(str(tmp_path))


def test_spec_model_types_follow_registry(renamed):
    import yunshu_engine.engine as ve

    spec = ve.Engine.is_spec_model_type
    assert spec("qwen4_exp") and spec("qwen4_moe")
    assert spec("qwen3_5") and spec("qwen3_5_moe")
    assert not spec("qwen3_5_text") and not spec("qwen4_exp_text")
    assert not spec("qwen9") and not spec(None)


def test_renamed_type_engages_mtp_head_check(renamed, tmp_path):
    from yunshu_engine import mtp_checkpoint as mlxvlm_mtp

    _pack(tmp_path, "qwen4_moe")
    assert mlxvlm_mtp.mtp_head_problem(str(tmp_path)) is None


def test_kld_detect_arch_follows_registry(renamed, tmp_path):
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "kld_capture_under_test",
        Path(__file__).resolve().parents[2] / "scripts/kldcap/capture.py",
    )
    capture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(capture)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}
        )
    )
    assert capture.detect_arch(str(tmp_path)) == "qwen4"


def test_modules_apply_to_present_skip_absent(monkeypatch):
    monkeypatch.setattr(fam, "QWEN4_MODEL_TYPES", ("qwen4_exp", "qwen4_zzz"))
    present = types.ModuleType("mlx_vlm.models.qwen4_zzz.language")
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.qwen4_zzz.language", present)
    monkeypatch.setitem(
        sys.modules, "mlx_vlm.models.qwen4_exp.language", None
    )  # absent: ImportError
    assert fam.qwen4_model_modules("language") == [present]
    assert fam.qwen4_first_module("language") is present
    assert fam.loaded_qwen4_modules("language") == [present]
    other = types.ModuleType("mlx_vlm.models.qwen4_exp.language")
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.qwen4_exp.language", other)
    assert fam.qwen4_model_modules("language") == [other, present]
    assert fam.qwen4_model_modules("nonexistent_sub_xyz") == []


def test_no_new_literal_qwen4_exp_in_code():
    repo = Path(__file__).resolve().parents[2]
    pat = re.compile(
        r"""["']qwen4_exp(_text)?["']|models\.qwen4_exp|drafters\.qwen4_exp|qwen4_exp_mtp"""
    )
    bad = []
    root = repo / "python"
    for path in [*root.rglob("*.py"), *(repo / "scripts" / "verify").rglob("*.py")]:
        if path.relative_to(repo).as_posix().endswith("arch/qwen4/family.py"):
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            if pat.search(line):
                bad.append(f"{path.relative_to(repo)}:{n}: {line.strip()}")
    assert not bad, (
        "use yunshu_engine.arch.qwen4.family instead of a literal:\n" + "\n".join(bad)
    )


def test_text_sub_config_type_is_qwen4():
    """2026-11-08 M5 yv: the real Flash-Next checkpoint's language model reports args.model_type
    'qwen4_exp_text' (config.json text_config.model_type); the driver routed it to the generic layer and
    decoded without speculation. The text sub-config type must count as Qwen4."""
    from yunshu_engine.arch.qwen4.family import is_qwen4_family, is_qwen4_type

    assert is_qwen4_type("qwen4_exp_text")
    assert is_qwen4_type("qwen4_exp")
    assert not is_qwen4_type("qwen3_5_text")
    assert not is_qwen4_type("qwen4_exp_textual")
    assert is_qwen4_family(
        {"model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp_text"}}
    )
    assert is_qwen4_family(
        {"model_type": "other", "text_config": {"model_type": "qwen4_exp_text"}}
    )


def test_unregistered_qwen4_exp_architecture_names_the_model_type_to_add():
    # a renamed official release: Qwen4-Exp classes under a model_type the registry does not name
    cfg = {
        "model_type": "qwen4_zzz",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
    }
    assert fam.unregistered_qwen4_type(cfg) == "qwen4_zzz"
    text_only = {
        "model_type": "qwen4_zzz_text",
        "architectures": ["Qwen4ExpForCausalLM"],
    }
    assert fam.unregistered_qwen4_type(text_only) == "qwen4_zzz"
    nested = {
        "text_config": {"model_type": "qwen4_zzz_text"},
        "architectures": ["Qwen4ExpForConditionalGeneration"],
    }
    assert fam.unregistered_qwen4_type(nested) == "qwen4_zzz"


def test_registered_or_unrelated_checkpoints_are_not_flagged():
    flash = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
    }
    assert fam.unregistered_qwen4_type(flash) is None
    flash_text = {
        "model_type": "qwen4_exp_text",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
    }
    assert fam.unregistered_qwen4_type(flash_text) is None
    other = {
        "model_type": "qwen4_zzz",
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    }
    assert fam.unregistered_qwen4_type(other) is None
    no_arch = {"model_type": "qwen4_zzz"}
    assert fam.unregistered_qwen4_type(no_arch) is None
    assert fam.unregistered_qwen4_type(None) is None


def test_unregistered_type_is_counted_and_warned_once(caplog):
    from yunshu_engine import fallbacks

    fallbacks.reset()
    cfg = {
        "model_type": "qwen4_zzz",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
    }
    with caplog.at_level("WARNING"):
        assert fam.note_unregistered_qwen4(cfg) == "qwen4_zzz"
        assert fam.note_unregistered_qwen4(cfg) == "qwen4_zzz"
    counts = fallbacks.counts()["qwen4_unregistered_model_type"]
    assert counts["count"] == 2
    assert "'qwen4_zzz'" in counts["first"] and "QWEN4_MODEL_TYPES" in counts["first"]
    assert (
        sum("qwen4_unregistered_model_type" in r.getMessage() for r in caplog.records)
        == 1
    )
    fallbacks.reset()
    assert (
        fam.note_unregistered_qwen4(
            {
                "model_type": "qwen4_exp",
                "architectures": ["Qwen4ExpForConditionalGeneration"],
            }
        )
        is None
    )
    assert "qwen4_unregistered_model_type" not in fallbacks.counts()
    fallbacks.reset()


def test_registry_load_hooks_notes_an_unregistered_qwen4_type(monkeypatch):
    # engine_load stays family-free: the note runs where no arch serves the model_type (registry.load_hooks)
    from yunshu_engine.arch import registry

    seen = []
    monkeypatch.setattr(
        fam, "note_unregistered_qwen4", lambda cfg: seen.append(cfg.get("model_type"))
    )
    cfg = {
        "model_type": "qwen4_zzz",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
    }
    monkeypatch.setattr(fam, "note_unregistered_qwen4", lambda cfg: "qwen4_zzz")
    with pytest.raises(UnregisteredArchitectureError, match="QWEN4_MODEL_TYPES"):
        registry.load_hooks(cfg)
    assert seen == []


def test_registered_qwen4_type_loads_hooks_without_error():
    from yunshu_engine.arch import registry

    registry.load_hooks(
        {
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
        }
    )


def test_no_qwen4_type_literal_gate_outside_the_registry():
    # one registry: a model_type string is compared nowhere but family.py (generic gdn_flavor tables hold class names)
    root = Path(__file__).resolve().parents[2] / "python"
    pat = re.compile(
        r"""(==|!=|\bin\b|startswith\()\s*[(\[{]?\s*["']qwen4(_exp)?["']"""
    )
    hits = [
        f"{p.relative_to(root)}:{i}"
        for p in root.rglob("*.py")
        if p.name != "family.py"
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if pat.search(line) and not re.search(r"\b(arch|kind) ==", line)
    ]
    assert hits == []


def test_the_family_declares_its_long_context_workspace_bound():
    from yunshu_engine.arch import registry
    from yunshu_engine.arch.manifest import LoadHooks

    hooks = registry.load_hooks({"model_type": "qwen4_moe"})
    assert hooks.workspace_per_context_cap() == (8192, 131072)
    assert (
        LoadHooks().workspace_per_context_cap() is None
    )  # a family without a declared bound keeps the probe's fit
