"""Parity oracle for the two vendored ``qwen35_gdn_prework`` sources (the q8 oMLX tree and the q4 Flash-Next tree).

``fixtures/gdn_prework_kernels.json`` is the recording of both sources before they are merged into one: every metal_kernel their
builders create (name, input / output names, header and source hashes), their scalar constants, function names and the hashes of
their long source strings. Merging the trees into one source (the ``VARIANT`` mechanism) must keep both recordings identical."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")

import gdn_prework_record as rec  # noqa: E402

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "gdn_prework_kernels.json").read_text()
)


@pytest.mark.parametrize("variant", ["q8", "q4"])
def test_the_kernels_each_variant_builds_are_byte_identical(variant):
    now = rec.record(rec.MODULES[variant])
    assert now["kernels"] == FIXTURE[variant]["kernels"]


@pytest.mark.parametrize("variant", ["q8", "q4"])
def test_the_long_source_strings_are_identical(variant):
    assert rec.record(rec.MODULES[variant])["sources"] == FIXTURE[variant]["sources"]


@pytest.mark.parametrize("variant", ["q8", "q4"])
def test_the_scalar_constants_and_functions_are_unchanged(variant):
    now = rec.record(rec.MODULES[variant])
    assert now["constants"] == FIXTURE[variant]["constants"]
    assert now["functions"] == FIXTURE[variant]["functions"]


def test_the_recording_is_not_trivial():
    assert len(FIXTURE["q4"]["kernels"]) >= 8 and len(FIXTURE["q8"]["kernels"]) >= 8
    assert any(
        k["name"] == "omlx_qwen4_gdn_verify_step_q4_states"
        for k in FIXTURE["q4"]["kernels"]
    )
