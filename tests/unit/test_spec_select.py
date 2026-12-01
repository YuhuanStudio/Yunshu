import json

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


def test_every_measured_entry_cites_its_run():
    from yunshu_engine.arch import qwen4, qwen35

    for table in (qwen35.MEASURED_DRAFT, qwen4.MEASURED_DRAFT):
        for model_type, (kind, evidence) in table.items():
            assert (
                kind in ("mtp", "dflash") and "-" in evidence and len(evidence) > 20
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
