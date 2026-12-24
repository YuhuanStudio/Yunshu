"""The APC SSD tier is on by default: where it lives, how to switch it off, what
namespaces its states, and the doctor line."""

from __future__ import annotations

import importlib
import shutil
from pathlib import Path

from yunshu_engine import paths

doctor = importlib.import_module("yunshu_gateway.diagnostics")


def test_default_dir_is_under_the_yunshu_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("YUNSHU_APC_DISK", raising=False)
    monkeypatch.delenv("YUNSHU_APC_DISK_DIR", raising=False)
    assert paths.apc_dir() == tmp_path / ".yunshu" / "cache" / "apc"


def test_dir_override_and_opt_out(monkeypatch, tmp_path):
    monkeypatch.setenv("YUNSHU_APC_DISK_DIR", str(tmp_path / "x"))
    assert paths.apc_dir() == tmp_path / "x"
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    assert paths.apc_dir() is None


def test_namespace_follows_the_weights(tmp_path):
    from yunshu_engine.engine import Engine

    (tmp_path / "config.json").write_text("{}")
    w = tmp_path / "model.safetensors"
    w.write_bytes(b"a" * 10)
    eng = Engine.__new__(Engine)
    eng._model_path = str(tmp_path)
    first = eng._apc_disk_namespace()
    assert first == eng._apc_disk_namespace()
    w.write_bytes(b"b" * 11)  # the checkpoint was replaced in place
    assert eng._apc_disk_namespace() != first


def _free_gib(monkeypatch, gib):
    """The doctor's free-space probe, independent of the host disk that holds tmp."""
    import collections

    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _p: usage(1 << 50, 0, int(gib * 1024**3))
    )


def test_doctor_warns_when_free_space_is_low(monkeypatch, tmp_path):
    monkeypatch.setenv("YUNSHU_APC_DISK_DIR", str(tmp_path / "apc"))
    _free_gib(monkeypatch, 0.5)
    assert doctor.check_prefix_disk().status == "warn"


def test_doctor_reports_the_tier(monkeypatch, tmp_path):
    monkeypatch.setenv("YUNSHU_APC_DISK_DIR", str(tmp_path / "apc"))
    _free_gib(monkeypatch, 500)
    c = doctor.check_prefix_disk()
    assert c.status == "ok" and str(tmp_path / "apc") in c.detail
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    c = doctor.check_prefix_disk()
    assert c.status == "ok" and "off" in c.detail
    assert isinstance(tmp_path, Path)


def test_doctor_lists_the_storage_tiers_and_flags_an_unmounted_one(
    monkeypatch, tmp_path
):
    mounted = tmp_path / "ext"
    mounted.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("YUNSHU_APC_DISK_DIR", str(tmp_path / "apc"))
    monkeypatch.delenv("YUNSHU_APC_DISK_TIERS", raising=False)
    assert doctor.check_prefix_tiers() is None
    monkeypatch.setenv(
        "YUNSHU_APC_DISK_TIERS",
        f"{mounted}@8,/Volumes/yunshu-absent-volume/apc",
    )
    c = doctor.check_prefix_tiers()
    assert c.status == "warn" and "NOT MOUNTED" in c.detail
    assert str(mounted) in c.detail and "not profiled" in c.detail
    monkeypatch.setenv("YUNSHU_APC_DISK_TIERS", str(mounted))
    assert doctor.check_prefix_tiers().status == "ok"


def test_explicit_true_keeps_the_disk_tier_under_the_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("YUNSHU_APC_DISK_DIR", raising=False)
    monkeypatch.setenv("YUNSHU_APC_DISK", "true")
    assert paths.apc_dir() == tmp_path / ".yunshu" / "cache" / "apc"
    monkeypatch.setenv("YUNSHU_APC_DISK", "false")  # control: the value matters
    assert paths.apc_dir() is None


def test_explicit_false_switches_the_disk_tier_off(monkeypatch, tmp_path):
    monkeypatch.setenv("YUNSHU_APC_DISK", "false")
    assert paths.apc_dir() is None
    monkeypatch.setenv("YUNSHU_APC_DISK", "true")  # control: "true" keeps the tier
    assert paths.apc_dir() is not None


def test_untruncated_yarn_selects_its_own_namespace(tmp_path):
    """(H98 R3) States saved with the rounded frequencies are not restored; every other
    checkpoint keeps its namespace."""
    from yunshu_engine.engine import Engine

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"x")
    eng = Engine.__new__(Engine)
    eng._model_path = str(tmp_path)
    plain = eng._apc_disk_namespace()
    eng._yarn_untruncated = False
    assert eng._apc_disk_namespace() == plain
    eng._yarn_untruncated = True
    assert eng._apc_disk_namespace() != plain
