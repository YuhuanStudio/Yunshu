"""HWV-1 step 2: every module reads DeviceCaps; the old per-module rules are the frozen oracle.

The pre-migration rules are kept verbatim below. Over a grid of devices x macOS x metallib, each migrated function must equal its old rule, except for
the rows the single NAX definition changes ON PURPOSE: an M5 on a macOS (< 26.2) or a wheel without the NAX kernels is no longer "NAX" for
``nax_prefill`` / ``attn_prefill`` / ``sdpa_chunk``, and the ``p`` suffix needs generation 18 everywhere (the oMLX rule, now the only rule). The
divergence set is asserted exactly, so any other drift fails."""

import itertools
import re

import pytest

from yunshu_engine.kernels import gpu_probe, nax_prefill, sdpa_chunk


def _gen(arch):
    m = re.fullmatch(r"applegpu_g(\d+)[a-z]+", arch)
    return int(m[1]) if m else None


# ---- the old rules, verbatim --------------------------------------------------------------------------------
def old_m5_class(name, arch):  # nax_prefill.m5_class
    return name.startswith("Apple M5") and _gen(arch) in (17, 18)


def old_is_nax_available(arch, os_version, lib):  # omlx.is_nax_available
    ok = False
    match = re.fullmatch(r"applegpu_g(\d+)([a-z])", arch)
    if os_version >= (26, 2) and match is not None:
        gen, suffix = int(match.group(1)), match.group(2)
        ok = gen >= (18 if suffix == "p" else 17)
    return ok and lib


def old_pre_nax_device(arch):  # sdpa_chunk.pre_nax_device
    gen = _gen(arch)
    return gen is not None and gen < 17


def old_qsa_ready(arch):  # qsa_sparse_prefill.ready, lane_qmm._resolve_variant == "m5"
    return _gen(arch) in (17, 18)


ARCHS = [
    "applegpu_g13g",
    "applegpu_g14s",
    "applegpu_g15s",
    "applegpu_g16s",
    "applegpu_g17s",
    "applegpu_g17p",
    "applegpu_g17g",
    "applegpu_g18p",
    "applegpu_g18s",
    "applegpu_g19s",
]
OSES = ["15.1", "26.1", "26.2", "27.0"]
GRID = [
    (a, "Apple M5 Max" if _gen(a) >= 17 else "Apple M3 Max", o, l)
    for a, o, l in itertools.product(ARCHS, OSES, [True, False])
]  # a physical device has its own name


def _caps(arch, name, os, lib):
    return gpu_probe.build_caps(
        {"architecture": arch, "device_name": name},
        os_version=os,
        mlx_version="0.32.4",
        metallib_nax=lib,
    )


def _os(text):
    return tuple(int(p) for p in text.split(".")[:2])


@pytest.fixture
def with_caps(monkeypatch):
    def use(c):
        monkeypatch.setattr(gpu_probe, "caps", lambda: c)

    return use


def test_omlx_is_nax_available_equals_the_old_rule_everywhere(with_caps):
    from yunshu_engine.arch.qwen35.kernels.omlx import is_nax_available

    for arch, name, os, lib in GRID:
        with_caps(_caps(arch, name, os, lib))
        assert is_nax_available() == old_is_nax_available(arch, _os(os), lib), (
            arch,
            os,
            lib,
        )


def test_nax_prefill_gate_changes_only_where_the_one_definition_says_so(with_caps):
    diverged = set()
    for arch, name, os, lib in GRID:
        with_caps(_caps(arch, name, os, lib))
        new, old = nax_prefill.m5_class(), old_m5_class(name, arch)
        if new != old:
            diverged.add((arch, name, os, lib))
            assert old and not new, (
                arch,
                name,
                os,
                lib,
            )  # the new rule only ever takes NAX AWAY from a device that cannot use it
            assert _os(os) < (26, 2) or not lib or arch == "applegpu_g17p", (
                arch,
                os,
                lib,
            )
    # every old-true row on a too-old OS / without the kernels / p-suffix g17 diverges, nothing else
    expected = {
        (a, n, o, l)
        for a, n, o, l in GRID
        if old_m5_class(n, a) and not old_is_nax_available(a, _os(o), l)
    }
    assert diverged == expected


def test_sdpa_chunk_gate_changes_only_for_gpus_the_old_rule_called_nax(with_caps):
    for arch, name, os, lib in GRID:
        with_caps(_caps(arch, name, os, lib))
        new, old = sdpa_chunk.pre_nax_device(), old_pre_nax_device(arch)
        assert new == (
            _gen(arch) is not None and not old_is_nax_available(arch, _os(os), lib)
        ), (arch, os, lib)  # the one definition, exactly
        if new != old:
            # M1-M4 stay pre-NAX; only a generation >= 17 device that cannot use NAX becomes pre-NAX (it runs MLX's unfused fallback)
            assert (
                new
                and not old
                and _gen(arch) >= 17
                and not old_is_nax_available(arch, _os(os), lib)
            ), (arch, os, lib)
        if _gen(arch) < 17:
            assert new and old


def test_hardware_fragment_layout_is_the_old_generation_rule(with_caps):
    for arch, name, os, lib in GRID:
        assert _caps(arch, name, os, lib).m5_fragments == old_qsa_ready(arch)


def test_force_device_still_overrides_for_tests(monkeypatch):
    monkeypatch.setitem(sdpa_chunk._STATE, "force_device", True)
    assert sdpa_chunk.pre_nax_device() is True
    monkeypatch.setitem(sdpa_chunk._STATE, "force_device", False)
    assert sdpa_chunk.pre_nax_device() is False


# ---- the Flash-Next kernels' generation reads (tf_flash_next/threads.py, base.py), old rules verbatim ------------------------------
def old_probes(arch):  # threads._probes
    found = re.match(r"applegpu_g(\d+)", arch)
    return not found or int(found.group(1)) < 15


def old_base_generation(arch):  # base._generation
    digits = "".join(ch for ch in arch.removeprefix("applegpu_g") if ch.isdigit())
    return int(digits) if digits else 0


@pytest.mark.parametrize("arch", ARCHS + ["", "air64_v26", "applegpu_g17", "weird"])
def test_flash_next_kernel_generation_reads_equal_the_old_rules(arch):
    g = gpu_probe.build_caps(
        {"architecture": arch, "device_name": "x"},
        os_version="26.2",
        mlx_version="0.32.4",
        metallib_nax=True,
    ).generation
    assert (g is None or g < 15) == old_probes(arch)
    assert (
        (g or 0) == old_base_generation(arch) or arch == "air64_v26"
    )  # air64_v26 has digits the old digit scan picked up (26); no physical Mac reports it
