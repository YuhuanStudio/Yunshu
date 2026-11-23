"""Unit tests for the KV-kind probe (MODM DESIGN section 2, M-5/M-8/M-9). Pure python with fakes, no mlx."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from yunshu_engine.arch.plan import BlockChoice
from yunshu_engine.arch.plan_probes.kv import kv_kind

KV_SRC = (
    Path(__file__).resolve().parents[2]
    / "python"
    / "yunshu_engine"
    / "arch"
    / "plan_probes"
    / "kv.py"
)


def _att(kind, unsupported=""):
    return BlockChoice(kind, unsupported=unsupported)


def _mod(**attrs):
    return SimpleNamespace(**attrs)


@pytest.mark.parametrize(
    ("attention", "expected"),
    [
        ("plain_gqa", "slot_ragged"),
        ("qk_norm_gqa", "slot_ragged"),
        ("sliding_window_attention", "rotating_window"),
        ("gated_delta", "recurrent_state"),
    ],
)
def test_direct_attention_mapping(attention, expected):
    got = kv_kind(_att(attention), None, {}, 0)
    assert got.kind == expected
    assert got.unsupported == ""
    assert got.split_invariant is False


def test_mla_without_indexer_is_mla_latent():
    got = kv_kind(_att("mla_attention"), _mod(), {"kv_lora_rank": 512}, 0)
    assert got.kind == "mla_latent"
    assert got.unsupported == ""


def test_mla_with_index_topk_is_indexed():
    got = kv_kind(_att("mla_attention"), _mod(), {"index_topk": 2048}, 0)
    assert got.kind == "mla_latent_indexed"


def test_mla_with_zero_index_topk_is_not_indexed():
    got = kv_kind(_att("mla_attention"), _mod(), {"index_topk": 0}, 0)
    assert got.kind == "mla_latent"


def test_mla_with_indexer_attribute_is_indexed():
    got = kv_kind(_att("mla_attention"), _mod(indexer=object()), {}, 0)
    assert got.kind == "mla_latent_indexed"


def test_compress_ratio_positive_is_compressed():
    got = kv_kind(_att("plain_gqa"), None, {"compress_ratios": [0, 4, 4]}, 1)
    assert got.kind == "compressed"
    assert got.unsupported == ""


def test_compress_ratio_takes_precedence_over_mla():
    got = kv_kind(
        _att("mla_attention"), _mod(indexer=object()), {"compress_ratios": [4]}, 0
    )
    assert got.kind == "compressed"


def test_compress_ratio_zero_keeps_attention_mapping():
    got = kv_kind(_att("plain_gqa"), None, {"compress_ratios": [0, 0]}, 1)
    assert got.kind == "slot_ragged"


def test_compress_ratio_index_out_of_range_is_guarded():
    got = kv_kind(_att("sliding_window_attention"), None, {"compress_ratios": [4]}, 3)
    assert got.kind == "rotating_window"


def test_compress_ratio_none_is_guarded():
    got = kv_kind(_att("plain_gqa"), None, {"compress_ratios": None}, 0)
    assert got.kind == "slot_ragged"


def test_gated_delta_ignores_compress_ratio():
    got = kv_kind(_att("gated_delta"), None, {"compress_ratios": [4]}, 0)
    assert got.kind == "recurrent_state"


def test_other_attention_carries_reason():
    reason = "missing attribute q_norm"
    got = kv_kind(_att("other", unsupported=reason), None, {}, 0)
    assert got.kind == "other"
    assert got.unsupported == reason
    assert got.split_invariant is False


def test_other_attention_with_compress_ratio_stays_unsupported():
    reason = "missing attribute q_proj"
    got = kv_kind(_att("other", unsupported=reason), None, {"compress_ratios": [4]}, 0)
    assert got.kind == "other"
    assert got.unsupported == reason


def test_no_model_type_string_in_probe_source():
    tree = ast.parse(KV_SRC.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id != "model_type"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "model_type"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value != "model_type"
