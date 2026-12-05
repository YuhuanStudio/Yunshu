"""Installed competitor versions vs the pinned ones: local directory scan only (tmp trees, no host path)."""

from __future__ import annotations

import json

import pytest

from tests.support.harness_path import use_harness

use_harness()
import fullcmp_installed_versions as iv  # noqa: E402


def test_version_order_handles_rc_dev_padding_and_llama_builds():
    p = lambda s: iv._padded(iv.parse_version(s))  # noqa: E731
    assert p("0.7.3rc1") < p("0.7.3") < p("0.8.3")
    assert p("0.7.4.dev1") < p("0.7.4")
    assert p("1.7") == p("1.7.0") and p("1.7") < p("1.7.1")
    assert p("b12061") < p("b12651")
    assert p("1.3.4") < p("1.10.0")
    with pytest.raises(ValueError):
        iv.parse_version("main")


def _tree(tmp_path):
    for name in (
        "splash-1.5.0",
        "splash-1.8.0",
        "tensorfold-1.3.4",
        "llama.cpp-b12651",
        "llama.cpp-b12999",
        "kapitsa-0.2.31",
        "notes",
    ):
        (tmp_path / name).mkdir()
    site = tmp_path / "venvs" / "omlx-0.9.0" / "lib" / "python3.13" / "site-packages"
    (site / "mlx_vlm-0.9.1.dist-info").mkdir(parents=True)
    (site / "mlx-0.32.4.dist-info").mkdir()
    (tmp_path / "venvs" / "omlx-0.9.0").mkdir(exist_ok=True)
    return tmp_path


def test_scan_reads_directory_names_and_dist_info(tmp_path):
    root = _tree(tmp_path)
    got = iv.scan([root, root / "venvs", root / "absent"])
    assert [i["version"] for i in got["splash"]] == ["1.5.0", "1.8.0"]
    assert [i["version"] for i in got["llama.cpp"]] == ["12651", "12999"]
    assert (
        got["mlx-vlm"][0]["version"] == "0.9.1" and got["mlx"][0]["version"] == "0.32.4"
    )
    assert "notes" not in json.dumps(got)


def test_pinned_takes_the_highest_pin_per_family_from_the_harness_table():
    pins = iv.pinned(iv.be.STATIC_VERSIONS)
    assert pins["splash"] == "1.7.1" and pins["tensorfold"] == "1.3.4"
    assert pins["llama.cpp"] == "12651" and pins["omlx"] == "0.8.3"
    assert pins["mlx-vlm"] == "0.8.0" and pins["mlx-lm"] == "0.32.2"


def test_newer_than_pinned_lists_only_installs_above_the_pin(tmp_path):
    root = _tree(tmp_path)
    installed = iv.scan([root, root / "venvs"])
    newer = iv.newer_than_pinned(
        installed, {"splash": "1.7.1", "llama.cpp": "12651", "tensorfold": "1.3.4"}
    )
    assert [(n["family"], n["version"]) for n in newer] == [
        ("llama.cpp", "12999"),
        ("splash", "1.8.0"),
    ]
    assert iv.newer_than_pinned(installed, {"tensorfold": "1.3.4"}) == []


def test_main_prints_a_record_and_exits_zero(tmp_path, capsys):
    assert iv.main(["--root", str(_tree(tmp_path))]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["newer_installed_than_pinned"] and "no network" in rec["scope"]
