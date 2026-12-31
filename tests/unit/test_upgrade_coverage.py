"""What MLX 0.33.0 changed and no scored request can reach: each rule checked where it decides something."""

from __future__ import annotations

from importlib import metadata

import pytest

from yunshu_engine.apc import fingerprint as fp
from yunshu_engine.apc.disk_budget import DiskBudget


def test_a_drafter_window_directory_goes_with_its_namespace(tmp_path):
    root = tmp_path / "apc"
    windows = tmp_path / "apc.dflash-window"
    for name in ("gone", "live", "kept", "other"):
        (windows / name).mkdir(parents=True)
        (windows / name / "a.npy").write_bytes(b"x")
    (windows / "gone" / "b.npy.tmp").write_bytes(b"x")
    (windows / "other" / "notes.txt").write_bytes(b"x")  # not ours: never removed
    (root / "live").mkdir(parents=True)
    DiskBudget(root)._prune_window_dirs({"kept"})
    assert sorted(d.name for d in windows.iterdir()) == ["kept", "live", "other"]


def test_the_runtime_versions_are_read_and_an_absent_package_is_named():
    assert fp._installed("mlx") == metadata.version("mlx")
    assert fp._installed("no-such-distribution-of-yunshu") == "unknown"
    assert set(fp.arithmetic_extra(lambda _name: None, {})) >= {"mlx", "mlx_vlm"}


@pytest.mark.parametrize(
    ("value", "on"),
    [(None, False), ("", False), ("0", False), ("1", True), ("x", False)],
)
def test_int8_qmm_reads_the_variable_as_mlx_does(value, on):
    assert fp._int8_qmm_on(value) is on


def test_another_mlx_build_is_another_prefix_cache_namespace(tmp_path, monkeypatch):
    from yunshu_engine.engine import Engine

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"a" * 10)
    eng = Engine.__new__(Engine)
    eng._model_path = str(tmp_path)
    monkeypatch.setattr(fp, "_installed", lambda name: "0.33.0")
    first = eng._apc_disk_namespace()
    monkeypatch.setattr(fp, "_installed", lambda name: "0.33.1")
    assert eng._apc_disk_namespace() != first


def test_the_int8_setting_reaches_the_variable_mlx_reads(monkeypatch):
    from yunshu_engine import mlx_env, settings

    settings.clear_overrides()
    assert settings.get("YUNSHU_MLX_INT8_QMM") == "off"
    monkeypatch.setattr(mlx_env, "_int8_applied", [])
    monkeypatch.setenv("MLX_ENABLE_INT8_QMM", "1")
    assert mlx_env.apply_int8_qmm() == "0"
    assert mlx_env.serving_env()["MLX_ENABLE_INT8_QMM"] == "0"


@pytest.mark.parametrize(("installed", "reviewed"), [("0.8.6", True), ("9.9.9", False)])
def test_the_qk_norm_default_is_installed_only_for_a_reviewed_mlx_vlm(
    monkeypatch, installed, reviewed
):
    from yunshu_engine.kernels import gdn_qk_eps

    monkeypatch.setattr(metadata, "version", lambda _name: installed)
    try:
        assert gdn_qk_eps.install_lossless_default() is reviewed
    finally:
        gdn_qk_eps.uninstall_lossless_default()


@pytest.mark.parametrize(("release", "status"), [("14.6", "fail"), ("15.0", "ok")])
def test_the_doctor_holds_the_macos_floor_of_mlx_033(monkeypatch, release, status):
    from yunshu_gateway.diagnostics import system

    monkeypatch.setattr(system.sys, "platform", "darwin")
    monkeypatch.setattr(system.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(system.platform, "mac_ver", lambda: (release, ("", "", ""), ""))
    monkeypatch.setattr(system, "_sysctl", lambda _name: None)
    row = next(c for c in system.check_platform() if c.name == "macOS")
    assert row.status == status
    assert (status == "ok") or "15.0" in row.fix


def test_the_doctor_checks_versions_without_installed_metadata(monkeypatch):
    from yunshu_gateway.diagnostics import system

    monkeypatch.setattr(system, "min_versions", dict)
    rows = system.check_versions(pkg=lambda name: "0.1.0")
    assert {c.name for c in rows} == {f"version {n}" for n in system.MIN_VERSIONS}
