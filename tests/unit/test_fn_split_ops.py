"""scripts/research/fn_split_ops.py: the op grouping and the pass/fail summary of the Flash-Next split probe (no MLX)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import fn_split_ops as ops  # noqa: E402


def test_every_decoder_sub_module_maps_to_its_op_row():
    assert ops.op_of("L0.linear_attn") == "gdn"
    assert ops.op_of("L7.self_attn") == "qsa"
    assert ops.op_of("L3.mlp") == "moe"
    assert ops.op_of("L3.attn_hyper_connection") == "hyper_connection"
    assert ops.op_of("L3.mlp_hyper_connection") == "hyper_connection"
    assert ops.op_of("L1.ple") == "ple"


def test_cache_states_map_to_the_op_that_owns_them():
    assert ops.op_of("cache0.ArraysCache.state0") == "gdn"
    assert ops.op_of("cache4.KVCache.state1") == "qsa"
    assert ops.op_of("something.else") == "other"


def test_the_summary_names_the_op_and_the_members_that_differ():
    worst = {"L0.linear_attn": 0.0, "cache0.ArraysCache.state0": 1.5e-7, "L1.mlp": 0.0}
    s = ops.by_op(worst)
    assert (
        s["gdn"]["differs"] == ["cache0.ArraysCache.state0"]
        and s["gdn"]["members"] == 2
    )
    assert s["moe"]["max_abs_diff"] == 0.0
    assert not ops.passed(s)


def test_all_equal_passes_and_empty_ops_are_omitted():
    s = ops.by_op({"L0.linear_attn": 0.0, "L0.self_attn": 0.0})
    assert ops.passed(s) and set(s) == {"gdn", "qsa"}


def test_the_report_has_one_line_per_op():
    lines = ops.report(ops.by_op({"L0.linear_attn": 2e-7, "L0.mlp": 0.0}))
    assert any(line.startswith("gdn") and "DIFFERS" in line for line in lines)
    assert any(line.startswith("moe") and "bit-equal" in line for line in lines)


def test_the_control_row_is_the_cold_run_repeated_and_never_mixed_with_an_op():
    assert ops.op_of("control.L0.linear_attn") == "control"
    s = ops.by_op({"control.L0.linear_attn": 3e-7, "L0.linear_attn": 0.0})
    assert (
        s["control"]["differs"] == ["control.L0.linear_attn"]
        and s["gdn"]["max_abs_diff"] == 0.0
    )
    assert not ops.passed(s)


def test_an_op_row_with_no_recorded_module_is_reported_missing():
    assert (
        ops.missing_ops(
            [
                "L0.linear_attn",
                "L1.self_attn",
                "L0.mlp",
                "L0.attn_hyper_connection",
                "L0.ple",
            ]
        )
        == []
    )
    assert ops.missing_ops(["L0.linear_attn", "L1.self_attn", "L0.mlp", "L0.ple"]) == [
        "hyper_connection"
    ]
    assert ops.missing_ops([]) == list(ops.REQUIRED)
