"""The admission estimate (with its margin) covers the peak growth measured on a served model.

Qwen3.5-2B bf16, served with the draft on, peak growth over the active memory per request (jobs 1122-124808 and
1122-125718 of the REL line; prompt tokens, GiB): the estimate without the vocabulary-head transient ran 1.0 GiB short at
8K and 16K, and 0.6 GiB short at 52K, even after the 12% margin.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_engine import memory_admission as ma  # noqa: E402

GIB = 1 << 30
CONFIG_2B = {
    "model_type": "qwen3_5",
    "text_config": {
        "vocab_size": 248320,
        "hidden_size": 2048,
        "num_hidden_layers": 24,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "full_attention_interval": 4,
        "mtp_num_hidden_layers": 1,
    },
}
# (prompt tokens, measured peak growth in GiB), max_tokens 8
MEASURED_2B = [
    (8096, 2.48),
    (16456, 2.77),
    (34006, 3.35),
    (51556, 3.96),
    (104221, 5.78),
]


def gate_2b():
    return ma.build_gate(
        CONFIG_2B,
        total_bytes=128 * GIB,
        ceiling_gb=None,
        reserve_gb=None,
        measured=(12288, 0, 0),
        workspace=(1087178772, 11191),
    )


def test_the_2b_estimate_with_its_margin_covers_every_measured_peak():
    gate = gate_2b()
    for tokens, grown in MEASURED_2B:
        need = gate.estimate(tokens, 8) * (1 + ma.ESTIMATE_MARGIN) / GIB
        assert need >= grown, (tokens, round(need, 2), grown)


def test_the_head_transient_is_the_bf16_head_matrix_of_the_model():
    assert gate_2b().head_bytes == int(248320 * 2048 * 2 * 1.10)
    big = dict(CONFIG_2B, text_config=dict(CONFIG_2B["text_config"], hidden_size=5120))
    gate = ma.build_gate(
        big,
        total_bytes=128 * GIB,
        ceiling_gb=None,
        reserve_gb=None,
        measured=(12288, 0, 0),
    )
    assert gate.head_bytes == int(248320 * 5120 * 2 * 1.10)


def test_the_apc_store_reserve_does_not_charge_the_head_transient():
    gate = gate_2b()
    with_head = gate.apc_reserve_bytes(32768, storing=True)
    gate.head_bytes = 0
    assert with_head == gate.apc_reserve_bytes(32768, storing=True)


def test_a_quantized_head_adds_no_transient():
    quant = dict(CONFIG_2B, quantization={"bits": 4, "group_size": 64})
    gate = ma.build_gate(
        quant,
        total_bytes=128 * GIB,
        ceiling_gb=None,
        reserve_gb=None,
        measured=(12288, 0, 0),
    )
    assert gate.head_bytes == 0


def test_cache_descriptor_keeps_fixed_and_prefill_only_bytes():
    cost = ma.CacheCost.from_samples(
        256, 512, (2048 + 256 * 64, 256 * 32, 2), (2048 + 512 * 64, 512 * 32, 2)
    )
    assert cost == (64, 32, 2) and cost.fixed == 2048
    gate = ma.build_gate(
        {},
        total_bytes=16 * GIB,
        ceiling_gb=None,
        reserve_gb=None,
        measured=cost,
        workspace=(1000, 0),
    )
    assert gate.cache_fixed == 2048 and gate.kv_per_token == 64
    assert gate.expand_per_token == 16 and gate.retained_per_token == 32


def test_cache_descriptor_rejects_invalid_sample_lengths():
    import pytest

    for n1, n2 in ((256, 256), (512, 256), (-1, 256)):
        with pytest.raises(ValueError, match="increasing nonnegative"):
            ma.CacheCost.from_samples(n1, n2, (1, 0, 0), (2, 0, 0))
