"""F13: doctor dependency / capability / download / disk / cache checks, each with a fix."""

from __future__ import annotations

import importlib
import json

from yunshu_engine.apc import cache_report

doctor = importlib.import_module("yunshu_gateway.diagnostics")
doctor_system = importlib.import_module("yunshu_gateway.diagnostics.system")


def _by_name(checks):
    return {c.name: c for c in checks}


def test_version_guard_fails_below_minimum_with_upgrade_command():
    fake = {
        "mlx": "0.33.0",
        "mlx-lm": "0.30.0",
        "mlx-vlm": "0.7.4",
        "llguidance": "1.7.9",
    }
    checks = _by_name(doctor.check_versions(pkg=fake.get))
    assert checks["version mlx-lm"].status == "fail"
    assert "uv pip install" in checks["version mlx-lm"].fix
    assert checks["version llguidance"].status == "fail"
    assert "version mlx" not in checks


def test_version_guard_ok_and_missing_packages_are_not_version_failures():
    fake = {"mlx": "0.40.0", "mlx-lm": "0.32.2", "llguidance": "2.0"}
    (c,) = doctor.check_versions(pkg=fake.get)
    assert c.status == "ok"


def _pyproject_requirements() -> list[str]:
    import tomllib
    from pathlib import Path

    meta = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())[
        "project"
    ]
    extras = meta.get("optional-dependencies", {}).values()
    return [*meta["dependencies"], *(line for extra in extras for line in extra)]


def test_minimums_come_from_the_dependency_metadata(monkeypatch):
    import importlib.metadata

    try:
        importlib.metadata.distribution("yunshu")
    except importlib.metadata.PackageNotFoundError:
        # an environment made from the lock without the package itself: the tree says what the metadata would
        monkeypatch.setattr(
            importlib.metadata, "requires", lambda name: _pyproject_requirements()
        )
    mins = doctor_system.min_versions()
    assert set(mins) <= set(doctor_system.CHECKED_PACKAGES)
    assert {"mlx", "mlx-lm", "llguidance", "transformers"} <= set(mins)
    assert tuple(map(int, mins["mlx-lm"].split("."))) >= (0, 32, 0)


def test_fallback_minimums_mirror_pyproject():
    from packaging.requirements import Requirement

    floors: dict[str, str] = {}
    for line in _pyproject_requirements():
        r = Requirement(line)
        for spec in r.specifier:
            if spec.operator in (">=", "=="):
                floors[r.name] = spec.version
    for name, minimum in doctor_system.MIN_VERSIONS.items():
        assert floors[name] == minimum, name


def test_extras_missing_audio_and_llguidance_have_fixes():
    checks = _by_name(doctor.check_extras(pkg=lambda n: None))
    assert checks["extra audio"].status == "warn"
    assert "yunshu[audio]" in checks["extra audio"].fix
    assert checks["llguidance"].status == "fail" and checks["llguidance"].fix


def test_api_feature_state_flags_open_network_binding(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    c = _by_name(doctor.check_api_features("0.0.0.0"))["auth"]
    assert c.status == "warn" and "YUNSHU_AUTH_TOKEN" in c.fix
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "t")
    assert _by_name(doctor.check_api_features("0.0.0.0"))["auth"].status == "ok"


def test_half_downloaded_models_are_reported_with_pull_fix(tmp_path):
    half = tmp_path / "org" / "half"
    (half / ".cache" / "huggingface" / "download").mkdir(parents=True)
    (
        half / ".cache" / "huggingface" / "download" / "w.safetensors.incomplete"
    ).write_text("x")
    (half / "config.json").write_text("{}")
    missing = tmp_path / "gone"
    missing.mkdir()
    (missing / "config.json").write_text("{}")
    (missing / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-1.safetensors"}})
    )
    ok = tmp_path / "ok"
    ok.mkdir()
    (ok / "config.json").write_text("{}")
    (ok / "model.safetensors").write_bytes(b"x")
    checks = doctor.check_downloads(tmp_path)
    detail = " | ".join(c.detail for c in checks)
    assert "half" in detail and "gone" in detail and "ok:" not in detail
    assert all(c.status == "warn" and "yunshu pull" in c.fix for c in checks)


def test_disk_budget_warns_when_cache_cap_exceeds_free_space(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cache_report, "cache_targets", lambda: [("apc", tmp_path / "apc", 64 << 30)]
    )
    (c,) = doctor.check_disk_budget(tmp_path, free=lambda p: 10 << 30)
    assert c.status == "warn" and "YUNSHU_APC_DISK_GB" in c.fix
    (c,) = doctor.check_disk_budget(tmp_path, free=lambda p: 500 << 30)
    assert c.status == "ok"


def test_cache_integrity_check_points_at_gc(tmp_path, monkeypatch):
    from yunshu_engine.apc import disk_budget

    bad = tmp_path / "ns" / ("shard_" + "a" * 32 + ".safetensors")
    disk_budget.write_marker(bad.parent, None, None)
    bad.write_bytes(b"\x01")
    monkeypatch.setattr(
        cache_report, "cache_targets", lambda: [("apc", tmp_path, None)]
    )
    (c,) = doctor.check_cache_integrity()
    assert c.status == "warn" and "yunshu cache gc --apply" in c.fix
    bad.unlink()
    (c,) = doctor.check_cache_integrity()
    assert c.status == "ok"


def test_placement_warns_when_cache_volume_is_inside_the_write_reserve(tmp_path):
    from collections import namedtuple

    du = namedtuple("du", "total used free")
    models, apc = tmp_path / "models", tmp_path / "apc"
    models.mkdir()
    apc.mkdir()
    # 1 TiB volume, 50 GiB free: below the 10% reserve, so APC writes are dropped
    low = lambda p: du(1024 << 30, 974 << 30, 50 << 30)  # noqa: E731
    out = {
        c.name: c
        for c in doctor.check_placement(
            models, apc, usage=low, device=lambda p: 1, reserve_pct=10, reserve_gb=20
        )
    }
    assert out["placement prefix cache"].status == "warn"
    assert "YUNSHU_APC_DISK_DIR" in out["placement prefix cache"].fix
    assert "startup disk" in out["placement prefix cache"].detail
    roomy = lambda p: du(1024 << 30, 24 << 30, 1000 << 30)  # noqa: E731
    out = {
        c.name: c
        for c in doctor.check_placement(
            models, apc, usage=roomy, device=lambda p: 7 if p == apc else 1
        )
    }
    assert out["placement prefix cache"].status == "ok"
    assert "external" in out["placement prefix cache"].detail
    assert out["placement models"].status == "ok"
    assert [c.name for c in doctor.check_placement(models, None, usage=roomy)] == [
        "placement models"
    ]
