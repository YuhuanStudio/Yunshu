import json
from pathlib import Path

from yunshu_engine import spec_select

TARGET = {
    "model_type": "qwen3_5",
    "text_config": {"num_hidden_layers": 64, "hidden_size": 5120},
}


def _drafter(path, layers=64, hidden=5120):
    path.mkdir(parents=True)
    cfg = {"dflash_config": {}, "num_target_layers": layers, "hidden_size": hidden}
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "model.safetensors").write_bytes(b"x")
    return path


def _choose(tmp_path, monkeypatch, mtp=True):
    monkeypatch.setattr("yunshu_engine.model_discovery.hf_cache_snapshots", lambda: [])
    return spec_select.choose(
        TARGET, spec_family=True, mtp_capable=mtp, models_dir=tmp_path
    )


def test_auto_picks_matching_drafter(tmp_path, monkeypatch):
    d = _drafter(tmp_path / "incoai" / "Qwen3.8-27B-DFlash2")
    c = _choose(tmp_path, monkeypatch)
    assert (c.kind, c.drafter, c.automatic) == ("dflash", str(d), True)


def test_mismatched_drafter_ignored(tmp_path, monkeypatch):
    _drafter(tmp_path / "Other-DFlash", hidden=4096)
    assert _choose(tmp_path, monkeypatch).kind == "mtp"


def test_force_mtp_off_and_path(tmp_path, monkeypatch):
    _drafter(tmp_path / "x-DFlash2")
    monkeypatch.setenv("YUNSHU_DRAFT", "mtp")
    assert _choose(tmp_path, monkeypatch).kind == "mtp"
    monkeypatch.setenv("YUNSHU_DRAFT", "off")
    assert _choose(tmp_path, monkeypatch).kind == "none"
    monkeypatch.setenv("YUNSHU_DRAFT", "/some/dir")
    c = _choose(tmp_path, monkeypatch, mtp=False)
    assert (c.kind, c.drafter, c.automatic) == ("dflash", "/some/dir", False)


def test_non_spec_family(tmp_path):
    c = spec_select.choose(
        {}, spec_family=False, mtp_capable=False, models_dir=tmp_path
    )
    assert c.kind == "none"


def test_forced_drafter_for_another_target_fails_before_loading(tmp_path, monkeypatch):
    import pytest

    wrong = _drafter(tmp_path / "Flash-DFlash", layers=48, hidden=2560)
    monkeypatch.setenv("YUNSHU_DRAFT", str(wrong))
    with pytest.raises(ValueError, match="hidden_size 2560 != target hidden_size 5120"):
        _choose(tmp_path, monkeypatch)
    right = _drafter(tmp_path / "Right-DFlash")
    monkeypatch.setenv("YUNSHU_DRAFT", str(right))
    assert _choose(tmp_path, monkeypatch).drafter == str(right)


FLASH_NEXT = {
    "model_type": "qwen4_exp",
    "text_config": {"num_hidden_layers": 64, "hidden_size": 5120},
}


def test_flash_next_takes_the_mtp_head_even_with_a_drafter_on_disk(
    tmp_path, monkeypatch
):
    # triage-fn-mtp-vs-dflash3-258c14457298: MTP is ~25-34% faster than DFlash2 on Flash-Next
    _drafter(tmp_path / "incoai" / "Qwen3.8-Flash-Next-DFlash2")
    monkeypatch.setattr("yunshu_engine.model_discovery.hf_cache_snapshots", lambda: [])
    c = spec_select.choose(
        FLASH_NEXT, spec_family=True, mtp_capable=True, models_dir=tmp_path
    )
    assert (c.kind, c.drafter) == (
        "mtp",
        None,
    ) and "triage-fn-mtp-vs-dflash3" in c.reason


def test_a_model_type_without_a_measurement_takes_the_mtp_head_not_the_drafter(
    tmp_path, monkeypatch
):
    _drafter(tmp_path / "x-DFlash2")
    monkeypatch.setattr("yunshu_engine.model_discovery.hf_cache_snapshots", lambda: [])
    unmeasured = {
        "model_type": "some_new_family",
        "text_config": {"num_hidden_layers": 64, "hidden_size": 5120},
    }
    c = spec_select.choose(
        unmeasured, spec_family=True, mtp_capable=True, models_dir=tmp_path
    )
    assert c.kind == "mtp" and "no measured" in c.reason
    # without an MTP head an unmeasured drafter beats plain decode
    c = spec_select.choose(
        unmeasured, spec_family=True, mtp_capable=False, models_dir=tmp_path
    )
    assert c.kind == "dflash"


def test_a_drafter_measured_slower_is_not_taken_by_itself(tmp_path, monkeypatch):
    """The community drafter of MiniCPM-o 5.5 wins on code and loses on prose, Chinese and several requests."""
    target = {
        "model_type": "minicpmo5_5",
        "text_config": {"num_hidden_layers": 64, "hidden_size": 5120},
    }
    drafter = tmp_path / "incoai" / "Qwen3.8-27B-DFlash2"
    _drafter(drafter)
    monkeypatch.delenv("YUNSHU_DRAFT", raising=False)
    ask = lambda: spec_select.choose(  # noqa: E731
        target, spec_family=True, mtp_capable=False, models_dir=tmp_path
    )
    assert ask().kind == "none" and "YUNSHU_DRAFT" in ask().reason
    monkeypatch.setenv("YUNSHU_DRAFT", str(drafter))
    assert ask().kind == "dflash"


def test_every_measured_entry_cites_its_run():
    from yunshu_engine.arch import qwen4, qwen35

    for table in (qwen35.MEASURED_DRAFT, qwen4.MEASURED_DRAFT):
        for model_type, (kind, evidence) in table.items():
            assert (
                kind in ("mtp", "dflash", "none")
                and "-" in evidence
                and len(evidence) > 20
            ), model_type


def test_qwen3_5_automatic_drafter_cites_the_27b_triage(tmp_path, monkeypatch):
    _drafter(tmp_path / "incoai" / "Qwen3.8-27B-DFlash2")
    c = _choose(tmp_path, monkeypatch)
    assert (
        c.kind == "dflash"
        and "triage-27b-dflash-explicit-vs-mtp-050b46e62df9" in c.reason
    )


def test_measured_mtp_loss_shape_takes_plain_decode_but_force_still_works(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("yunshu_engine.model_discovery.hf_cache_snapshots", lambda: [])
    monkeypatch.setenv(
        "YUNSHU_SPEC_CALIBRATE", "0"
    )  # the per-shape table is the fallback when measuring is off
    nine = {
        "model_type": "qwen3_5",
        "text_config": {"num_hidden_layers": 32, "hidden_size": 4096},
    }
    auto = spec_select.choose(
        nine, spec_family=True, mtp_capable=True, models_dir=tmp_path
    )
    assert (auto.kind, auto.automatic) == ("none", True)
    assert "slower than no drafting" in auto.reason
    monkeypatch.setenv("YUNSHU_DRAFT", "mtp")
    assert (
        spec_select.choose(
            nine, spec_family=True, mtp_capable=True, models_dir=tmp_path
        ).kind
        == "mtp"
    )
    monkeypatch.delenv("YUNSHU_DRAFT")
    other = {
        "model_type": "qwen3_5",
        "text_config": {"num_hidden_layers": 40, "hidden_size": 4096},
    }
    assert (
        spec_select.choose(
            other, spec_family=True, mtp_capable=True, models_dir=tmp_path
        ).kind
        == "mtp"
    )


def test_every_measured_loss_shape_takes_plain_decode(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_SPEC_CALIBRATE", "0")
    from yunshu_engine.arch.qwen35 import MEASURED_MTP_LOSS

    monkeypatch.setattr("yunshu_engine.model_discovery.hf_cache_snapshots", lambda: [])
    for (layers, hidden), run in MEASURED_MTP_LOSS["qwen3_5"].items():
        cfg = {
            "model_type": "qwen3_5",
            "text_config": {"num_hidden_layers": layers, "hidden_size": hidden},
        }
        got = spec_select.choose(
            cfg, spec_family=True, mtp_capable=True, models_dir=tmp_path
        )
        assert got.kind == "none" and run.split()[0] in got.reason


def test_a_drafter_beside_the_target_is_found_without_the_models_dir_setting(
    tmp_path, monkeypatch
):
    """W-SPEEDSTOCK: the drafter at <root>/incoai/Qwen3.8-27B-DFlash2 was missed because only ~/.yunshu/models and the HF cache were
    searched; the target's own models root (<root>/<org>/<name>) is searched too."""
    monkeypatch.setattr("yunshu_engine.model_discovery.hf_cache_snapshots", lambda: [])
    d = _drafter(tmp_path / "root" / "incoai" / "Qwen3.8-27B-DFlash2")
    target_dir = tmp_path / "root" / "Jundot" / "Qwen3.8-27B-oQ4e-mtp"
    target_dir.mkdir(parents=True)
    elsewhere = tmp_path / "nothing-here"
    c = spec_select.choose(
        TARGET,
        spec_family=True,
        mtp_capable=True,
        models_dir=elsewhere,
        model_path=target_dir,
    )
    assert (c.kind, c.drafter, c.automatic) == ("dflash", str(d), True)
    # without the target path the unset models dir does not see it (the old behaviour)
    assert (
        spec_select.choose(
            TARGET, spec_family=True, mtp_capable=True, models_dir=elsewhere
        ).kind
        == "mtp"
    )


def test_the_configured_models_dir_is_searched(tmp_path, monkeypatch):
    monkeypatch.setattr("yunshu_engine.model_discovery.hf_cache_snapshots", lambda: [])
    monkeypatch.setenv("YUNSHU_MODELS_DIR", str(tmp_path / "mine"))
    d = _drafter(tmp_path / "mine" / "org" / "X-DFlash2")
    c = spec_select.choose(TARGET, spec_family=True, mtp_capable=True)
    assert c.kind == "dflash" and c.drafter == str(d)


def test_the_choice_and_the_rejected_candidates_are_logged(
    tmp_path, monkeypatch, caplog
):
    import logging

    monkeypatch.setattr("yunshu_engine.model_discovery.hf_cache_snapshots", lambda: [])
    _drafter(tmp_path / "Other-DFlash", hidden=4096)
    with caplog.at_level(logging.INFO, logger="yunshu_engine.spec_select"):
        c = _choose(tmp_path, monkeypatch)
    assert c.kind == "mtp"
    assert any(
        "Other-DFlash" in r.message
        and "not used" in r.message
        and "hidden_size" in r.message
        for r in caplog.records
    )


def test_an_hf_cache_repo_without_a_snapshot_directory_is_skipped_with_a_log_line(
    tmp_path, monkeypatch, caplog
):
    import logging
    import types

    from yunshu_engine import model_discovery

    rev = types.SimpleNamespace(
        last_modified=1,
        files=[
            types.SimpleNamespace(file_name="config.json"),
            types.SimpleNamespace(file_name="m.safetensors"),
        ],
        snapshot_path=str(tmp_path / "missing-snapshot"),
        size_on_disk=1,
        commit_hash="abcdef123456",
    )
    repo = types.SimpleNamespace(
        repo_type="model", repo_id="x/Qwen3.8-27B-DFlash2", revisions=[rev]
    )
    fake = types.SimpleNamespace(repos=[repo])
    monkeypatch.setattr("huggingface_hub.scan_cache_dir", lambda: fake)
    with caplog.at_level(logging.INFO, logger="yunshu_engine.model_discovery"):
        assert model_discovery.hf_cache_snapshots() == []
    assert any(
        "DFlash2" in r.message and "skipped" in r.message for r in caplog.records
    )


def test_a_found_drafter_and_an_explicit_draft_setting_win_over_calibration(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("yunshu_engine.model_discovery.hf_cache_snapshots", lambda: [])
    monkeypatch.setenv("YUNSHU_SPEC_CALIBRATE", "1")
    d = _drafter(tmp_path / "root" / "incoai" / "Qwen3.8-27B-DFlash2")
    target_dir = tmp_path / "root" / "Jundot" / "Qwen3.8-27B-oQ4e-mtp"
    target_dir.mkdir(parents=True)
    c = spec_select.choose(
        TARGET,
        spec_family=True,
        mtp_capable=True,
        models_dir=tmp_path / "none",
        model_path=target_dir,
        measure_path=str(target_dir),
    )
    # the drafter beside the target beats the MTP calibration
    assert (c.kind, c.drafter) == ("dflash", str(d))
    monkeypatch.setenv("YUNSHU_DRAFT", "off")
    assert (
        spec_select.choose(
            TARGET,
            spec_family=True,
            mtp_capable=True,
            models_dir=tmp_path,
            model_path=target_dir,
        ).kind
        == "none"
    )


QWEN4 = {
    "model_type": "qwen4_moe",
    "text_config": {"num_hidden_layers": 40, "hidden_size": 2048, "vocab_size": 248320},
}


def _sglang_drafter(path, taps=(19, 23, 27, 31, 35), hidden=2048, vocab=248320):
    """A converted sglang DFlash2 artifact (RadixArk/Qwen4-35B-A3B-Dflash2): num_target_layers is null."""
    path.mkdir(parents=True)
    cfg = {
        "dflash_config": {"target_layer_ids": list(taps)},
        "num_target_layers": None,
        "is_causal": True,
        "hidden_size": hidden,
        "vocab_size": vocab,
    }
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "model.safetensors").write_bytes(b"x")
    return path


def test_a_drafter_with_no_declared_depth_matches_by_what_it_reads_and_taps(tmp_path):
    d = _sglang_drafter(tmp_path / "RadixArk-Qwen4-35B-A3B-Dflash2")
    assert spec_select.drafter_matches(d, QWEN4)
    assert (
        spec_select.drafter_mismatch(json.loads((d / "config.json").read_text()), QWEN4)
        is None
    )
    assert not spec_select.drafter_matches(
        _sglang_drafter(tmp_path / "a-dflash", hidden=5120), QWEN4
    )
    assert not spec_select.drafter_matches(
        _sglang_drafter(tmp_path / "b-dflash", vocab=151936), QWEN4
    )
    shallow = {
        "text_config": {
            "num_hidden_layers": 30,
            "hidden_size": 2048,
            "vocab_size": 248320,
        }
    }
    assert "taps layer 35" in spec_select.forced_mismatch(d, shallow)


def test_the_drafter_directory_is_found_whatever_the_case_of_its_name(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("yunshu_engine.model_discovery.hf_cache_snapshots", lambda: [])
    d = _sglang_drafter(tmp_path / "RadixArk" / "Qwen4-35B-A3B-Dflash2")
    assert spec_select.find_dflash_drafter(QWEN4, tmp_path) == str(d)


def test_a_drafter_without_a_declared_depth_is_loaded_with_the_targets_depth(
    tmp_path, monkeypatch
):
    """First DFlash2 load of the official Qwen4 drafter: mlx-vlm's config refuses a null num_target_layers."""
    monkeypatch.setattr("yunshu_engine.paths.home", lambda: tmp_path / "home")
    d = _sglang_drafter(tmp_path / "RadixArk-Qwen4-35B-A3B-Dflash2")
    out = Path(spec_select.loader_drafter_dir(d, QWEN4))
    assert out != d and (out / "model.safetensors").is_symlink()
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["num_target_layers"] == 40 and cfg["dflash_config"][
        "target_layer_ids"
    ] == [19, 23, 27, 31, 35]
    # the source stays as it was
    assert json.loads((d / "config.json").read_text())["num_target_layers"] is None
    assert spec_select.loader_drafter_dir(d, QWEN4) == str(out)  # built once


def test_a_drafter_that_states_its_depth_is_loaded_as_it_is(tmp_path, monkeypatch):
    monkeypatch.setattr("yunshu_engine.paths.home", lambda: tmp_path / "home")
    d = _drafter(tmp_path / "incoai" / "Qwen3.8-27B-DFlash2")
    assert spec_select.loader_drafter_dir(d, TARGET) == str(d)


def test_a_causal_draft_block_is_withheld_from_the_loader_and_restored_on_the_drafter(
    tmp_path, monkeypatch
):
    """The artifact declares is_causal; DFlash2Config refuses it while the attention class implements it."""
    from types import SimpleNamespace

    monkeypatch.setattr("yunshu_engine.paths.home", lambda: tmp_path / "home")
    d = _sglang_drafter(tmp_path / "RadixArk-Qwen4-35B-A3B-Dflash2")
    out = Path(spec_select.loader_drafter_dir(d, QWEN4))
    assert json.loads((out / "config.json").read_text())["is_causal"] is False
    assert json.loads((d / "config.json").read_text())["is_causal"] is True
    layers = [
        SimpleNamespace(self_attn=SimpleNamespace(is_causal=False)) for _ in range(5)
    ]
    drafter = SimpleNamespace(layers=layers)
    assert spec_select.apply_declared_attention(drafter, out) is True
    assert all(layer.self_attn.is_causal for layer in layers)
    other = SimpleNamespace(
        layers=[SimpleNamespace(self_attn=SimpleNamespace(is_causal=False))]
    )
    assert (
        spec_select.apply_declared_attention(other, d) is False
        and not other.layers[0].self_attn.is_causal
    )


def test_a_causal_drafter_that_states_its_depth_still_gets_the_flag_handling(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("yunshu_engine.paths.home", lambda: tmp_path / "home")
    d = _sglang_drafter(tmp_path / "x-dflash")
    cfg = json.loads((d / "config.json").read_text())
    cfg["num_target_layers"] = 40
    (d / "config.json").write_text(json.dumps(cfg))
    out = Path(spec_select.loader_drafter_dir(d, QWEN4))
    assert json.loads((out / "config.json").read_text())["is_causal"] is False
