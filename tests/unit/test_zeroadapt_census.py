"""The zero-adaptation census as a test: every architecture in ``tests/fixtures/zeroadapt_census_pass.txt`` passes every cell
(load, chat, stream, forced tool grammar, prefix-cache hit == cold, SSD validator, solo == concurrent, no 5xx) with no Yunshu family
entry. The full walk is one process per type and takes a while, so it runs when its file is named, as its own M3 run:
``scripts/dev/m3run -- python -m pytest tests/unit/test_zeroadapt_census.py``. The list guards stay in the parallel suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support import zeroadapt_census as census  # noqa: E402


def _needs_metal() -> None:
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs Metal")


PASSING = [
    line.strip()
    for line in (
        Path(__file__).resolve().parents[1] / "fixtures" / "zeroadapt_census_pass.txt"
    )
    .read_text()
    .splitlines()
    if line.strip() and not line.startswith("#")
]


REFERENCE_OPEN = [
    line.strip()
    for line in (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "zeroadapt_census_reference_open.txt"
    )
    .read_text()
    .splitlines()
    if line.strip() and not line.startswith("#")
]


def test_the_passing_list_names_installed_architectures():
    assert set(PASSING) <= set(census.vlm_types())
    assert set(REFERENCE_OPEN) <= set(census.vlm_types())
    assert not set(PASSING) & set(REFERENCE_OPEN)


def test_the_cells_are_the_documented_ones():
    assert census.CELLS == (
        "load",
        "chat",
        "stream",
        "tool",
        "apc",
        "validator",
        "concurrent",
        "reference",
        "no_dropped",
        "speed_vs_stock",
        "no5xx",
    )


@pytest.mark.skipif(
    not any("test_zeroadapt_census" in arg for arg in sys.argv),
    reason="runs when named: m3run -- python -m pytest tests/unit/test_zeroadapt_census.py",
)
@pytest.mark.slow
@pytest.mark.timeout(7200)
def test_every_listed_architecture_passes_every_cell_with_no_family_entry():
    _needs_metal()  # a family runs a Metal kernel, and the image cells commit to the GPU
    failed = {}
    for model_type in PASSING:
        verdict = census.isolated(model_type)
        if verdict.get("status") != "pass":
            failed[model_type] = {
                "status": verdict.get("status"),
                "cells": {
                    k: v for k, v in verdict.get("cells", {}).items() if v[0] == "fail"
                },
                "msg": verdict.get("msg"),
            }
    assert not failed, failed


@pytest.mark.skipif(
    not any("test_zeroadapt_census" in arg for arg in sys.argv),
    reason="runs when named: m3run -- python -m pytest tests/unit/test_zeroadapt_census.py",
)
@pytest.mark.slow
@pytest.mark.timeout(7200)
def test_open_reference_findings_fail_only_the_reference_cell():
    """A listed type still differs from stock mlx-vlm and nothing else broke; one that now agrees must move to the pass list."""
    wrong = {}
    for model_type in REFERENCE_OPEN:
        verdict = census.isolated(model_type)
        failed = {k for k, v in verdict.get("cells", {}).items() if v[0] == "fail"}
        if failed != {"reference"}:
            wrong[model_type] = {
                "status": verdict.get("status"),
                "failed": sorted(failed),
                "msg": verdict.get("msg"),
            }
    assert not wrong, wrong


# packages that are not autoregressive language models: refused at load with a reason (or routed to the modality engine that owns them)
NON_LANGUAGE = [
    "diffusion_gemma",
    "llada2_moe",
    "embedding_gemma2",
    "rfdetr",
    "rt_detr_v2",
    "sam3d_body",
]


@pytest.mark.skipif(
    not any("test_zeroadapt_census" in arg for arg in sys.argv),
    reason="runs when named: m3run -- python -m pytest tests/unit/test_zeroadapt_census.py",
)
@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_non_language_packages_refuse_at_load_or_route():
    import json
    import subprocess

    repo = Path(__file__).resolve().parents[2]
    run = subprocess.run(
        [sys.executable, "-m", "tests.support.zeroadapt_census", "--nonlm", *NON_LANGUAGE],
        capture_output=True, text=True, timeout=1500, cwd=repo,
    )  # fmt: skip
    verdicts = {
        line.split(" ", 2)[1]: json.loads(line.split(" ", 2)[2])
        for line in run.stdout.splitlines()
        if line.startswith("NONLM ")
    }
    bad = {t: v for t, v in verdicts.items() if v["status"] != "pass"}
    assert set(verdicts) == set(NON_LANGUAGE) and not bad, (verdicts, run.stderr[-300:])


# VLM families whose tiny (vision tower + processor + 2x2 image) passes every image cell: load, describe, stream, apc (same image hits, another
# does not), concurrent, no5xx. qwen4_exp (Flash-Next) is covered by the T1 tiny checkpoint of tinyckpt (tiny://flashnext), not here.
IMAGE_FAMILIES = ["qwen3_5", "qwen3_vl", "qwen3_vl_moe", "qwen2_vl", "qwen2_5_vl"]


def test_the_image_families_are_the_ones_the_builder_knows():
    from tests.support import zeroadapt_image_census as image

    assert set(IMAGE_FAMILIES) == set(image.FAMILIES)


@pytest.mark.skipif(
    not any("test_zeroadapt_census" in arg for arg in sys.argv),
    reason="runs when named: m3run -- python -m pytest tests/unit/test_zeroadapt_census.py",
)
@pytest.mark.slow
@pytest.mark.timeout(3000)
def test_every_image_family_passes_every_image_cell():
    _needs_metal()  # a family runs a Metal kernel, and the image cells commit to the GPU
    import json
    import subprocess

    repo = Path(__file__).resolve().parents[2]
    run = subprocess.run(
        [sys.executable, "-m", "tests.support.zeroadapt_image_census", *IMAGE_FAMILIES],
        capture_output=True, text=True, timeout=2800, cwd=repo,
    )  # fmt: skip
    verdicts = {
        line.split(" ", 2)[1]: json.loads(line.split(" ", 2)[2])
        for line in run.stdout.splitlines()
        if line.startswith("IMAGE ")
    }
    bad = {t: v for t, v in verdicts.items() if v["status"] != "pass"}
    assert set(verdicts) == set(IMAGE_FAMILIES) and not bad, (bad, run.stderr[-300:])


def test_a_fused_switch_gate_up_is_saved_in_the_text_librarys_layout():
    mx = pytest.importorskip("mlx.core")
    from tests.support.zeroadapt_census import unfuse_switch_gate_up

    fused = mx.arange(2 * 6 * 3, dtype=mx.float32).reshape(2, 6, 3)
    out = unfuse_switch_gate_up(
        {
            "model.layers.1.mlp.switch_mlp.gate_up_proj.weight": fused,
            "model.embed.weight": mx.ones((2,)),
        }
    )
    assert sorted(out) == [
        "model.embed.weight",
        "model.layers.1.mlp.switch_mlp.gate_proj.weight",
        "model.layers.1.mlp.switch_mlp.up_proj.weight",
    ]
    assert bool(
        mx.array_equal(
            out["model.layers.1.mlp.switch_mlp.gate_proj.weight"], fused[:, :3]
        )
    ) and bool(
        mx.array_equal(
            out["model.layers.1.mlp.switch_mlp.up_proj.weight"], fused[:, 3:]
        )
    )
