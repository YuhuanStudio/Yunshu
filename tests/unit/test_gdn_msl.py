"""The Qwen4 fused GDN kernels (decode prework, B1/T1 decode step, S-row verify step) share their MSL through kernels/gdn_msl."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from yunshu_engine.kernels import gdn_msl

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "gdn_prework_kernels.json").read_text()
)["q4"]["sources"]
RENDERED = {
    "_QWEN4_DECODE_SOURCE": gdn_msl.decode_prework_source,
    "_QWEN4_DECODE_STEP_SOURCE": gdn_msl.decode_step_source,
    "_QWEN4_VERIFY_STEP_SOURCE": gdn_msl.verify_step_source,
}


def test_rendered_sources_are_the_recorded_byte_identical_kernels():
    for name, build in RENDERED.items():
        assert (
            hashlib.sha256(build().encode()).hexdigest().startswith(FIXTURE[name][:16])
        ), name


def test_the_two_trees_prework_is_one_template():
    for key, family in (("q4", True), ("q8", False)):
        recorded = json.loads(
            (
                Path(__file__).parent / "fixtures" / "gdn_prework_kernels.json"
            ).read_text()
        )[key]["sources"]["_SOURCE"]
        built = gdn_msl.prework_source(family)
        assert hashlib.sha256(built.encode()).hexdigest().startswith(recorded[:16])
        assert "@" not in built
    q35, q4 = gdn_msl.prework_source(False), gdn_msl.prework_source(True)
    assert "__QK_RMS_EPS__" in q35 and "__QK_RMS_EPS__" not in q4
    kernels = Path(gdn_msl.__file__).parent
    for tree in ("omlx", "omlx_q4"):
        assert (
            "uint channel_base"
            not in (kernels / tree / "gdn_prework.py")
            .read_text()
            .split("def _kernel")[0]
        )


def test_no_slot_is_left_unfilled():
    for build in RENDERED.values():
        assert "@" not in build()


def test_the_recurrence_and_norm_gate_exist_once_in_the_tree():
    text = Path(gdn_msl.__file__).read_text()
    assert text.count("float kv_mem =") == 1
    assert text.count("float row_out =") == 1
    prework = (Path(gdn_msl.__file__).parent / "omlx_q4" / "gdn_prework.py").read_text()
    assert "float kv_mem" not in prework and "simd_shuffle_xor(tv_sum" not in prework
