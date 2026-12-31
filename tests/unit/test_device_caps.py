"""DeviceCaps (kernels/gpu_probe): ONE definition of NAX, tested on a table of synthetic devices (CPU, no GPU read)."""

import pytest

from yunshu_engine.kernels.gpu_probe import build_caps, parse_architecture


def caps(arch, *, name="Apple M5 Max", os="26.2", mlx="0.32.4", lib=True):
    return build_caps(
        {"architecture": arch, "device_name": name},
        os_version=os,
        mlx_version=mlx,
        metallib_nax=lib,
    )


@pytest.mark.parametrize(
    ("arch", "kw", "nax", "fragments", "pre_nax"),
    [
        (
            "applegpu_g17s",
            {},
            True,
            True,
            False,
        ),  # M5 Max, macOS 26.2, NAX kernels present
        (
            "applegpu_g17s",
            {"os": "26.1"},
            False,
            True,
            True,
        ),  # the row the old rules classified two ways: M5 on a macOS without NAX kernels
        (
            "applegpu_g17s",
            {"lib": False},
            False,
            True,
            True,
        ),  # a wheel without the NAX kernels
        ("applegpu_g17p", {}, False, True, True),  # the p suffix needs generation 18
        ("applegpu_g18p", {}, True, True, False),
        ("applegpu_g17g", {"name": "Apple M5"}, True, True, False),
        ("applegpu_g16s", {"name": "Apple M4 Max"}, False, False, True),
        ("applegpu_g15s", {"name": "Apple M3 Max"}, False, False, True),
        (
            "air64_v26",
            {"name": "Apple Paravirtual device"},
            False,
            False,
            False,
        ),  # a VM: not a generation
        ("", {"name": "unknown"}, False, False, False),
    ],
)
def test_one_nax_definition(arch, kw, nax, fragments, pre_nax):
    c = caps(arch, **kw)
    assert (c.nax, c.m5_fragments, c.pre_nax) == (nax, fragments, pre_nax)


def test_architecture_parse_and_paravirtual():
    assert parse_architecture("applegpu_g17s") == (17, "s")
    assert parse_architecture("applegpu_g15g") == (15, "g")
    assert parse_architecture("air64_v26") == (None, "")
    assert caps("air64_v26", name="Apple Paravirtual device").paravirtual
    assert not caps("air64_v26", name="Something else").paravirtual


def test_mlx_qualification_is_separate_from_nax():
    assert caps("applegpu_g17s", mlx="0.32.3").mlx_nax_qualified
    assert not caps("applegpu_g17s", mlx="0.32.2").mlx_nax_qualified
    assert caps("applegpu_g17s", mlx="0.33").mlx_nax_qualified


def test_fingerprint_names_device_os_and_mlx():
    assert caps("applegpu_g17s").fingerprint() == "g17s+nax+mlx0.32.4+macos26.2"
    assert (
        caps("applegpu_g15s", os="15.1").fingerprint()
        == "g15s+nonax+mlx0.32.4+macos15.1"
    )
    assert (
        caps("applegpu_g17s", os="26.1").fingerprint()
        != caps("applegpu_g17s", os="26.2").fingerprint()
    )


# ---- the startup note when an M5-class chip cannot use NAX ----------------------------------------------------------------------
from yunshu_engine.kernels import gpu_probe  # noqa: E402


def test_note_for_an_m5_on_an_old_macos():
    note = gpu_probe.nax_note(caps("applegpu_g17s", os="26.1"))
    assert (
        note
        == "NAX disabled: macOS 26.2+ required (found 26.1) — update macOS for full speed"
    )


def test_note_for_an_m5_without_nax_kernels_in_the_wheel():
    assert (
        gpu_probe.nax_note(caps("applegpu_g17s", lib=False))
        == "NAX disabled: the installed MLX has no NAX kernels — update MLX for full speed"
    )


@pytest.mark.parametrize(
    "arch,kw",
    [
        ("applegpu_g17s", {}),
        ("applegpu_g15s", {"os": "15.1"}),
        ("applegpu_g16s", {"os": "26.1"}),
    ],
)
def test_no_note_when_nax_works_or_the_chip_never_had_it(arch, kw):
    assert gpu_probe.nax_note(caps(arch, **kw)) is None


def test_the_note_is_logged_once_per_process(monkeypatch, caplog):
    gpu_probe.reset_caps_for_tests()
    monkeypatch.setattr(gpu_probe, "caps", lambda: caps("applegpu_g17s", os="26.0"))
    with caplog.at_level("WARNING"):
        gpu_probe.log_nax_note()
        gpu_probe.log_nax_note()
    lines = [r.getMessage() for r in caplog.records if "NAX disabled" in r.getMessage()]
    assert lines == [
        "NAX disabled: macOS 26.2+ required (found 26.0) — update macOS for full speed"
    ]
    gpu_probe.reset_caps_for_tests()


def test_the_engine_logs_it_at_load_and_the_docs_say_it():
    # source-scan: the docs wording is the thing under test; the load-time call needs a real model load (GPU)
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    assert (
        "gpu_probe.log_nax_note()"
        in (root / "python/yunshu_engine/runner_build.py").read_text()
    )
    for doc in (
        "README.md",
        "frontend/docs/getting-started/quickstart.mdx",
        "frontend/docs/guides/cli.mdx",
        "frontend/docs/guides/troubleshooting.mdx",
    ):
        assert (
            "26.2" in (root / doc).read_text() and "NAX" in (root / doc).read_text()
        ), doc
