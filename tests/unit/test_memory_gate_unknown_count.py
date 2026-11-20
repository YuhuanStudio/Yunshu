"""A memory gate or load plan built with no readable KV geometry is counted, not silent."""

from types import SimpleNamespace

from yunshu_engine import fallbacks
from yunshu_engine import memory_admission as ma
from yunshu_engine.engine import Engine

GIB = 1 << 30
KW = dict(total_bytes=128 * GIB, ceiling_gb=None, reserve_gb=None)
LATENT = {
    "model_type": "glm5_next",
    "text_config": {
        "num_hidden_layers": 45,
        "hidden_size": 4096,
        "num_attention_heads": 64,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"] * 22
        + ["linear_attention"],
    },
}


def test_gate_without_geometry_or_measurement_counts_the_missing_gate():
    fallbacks.reset()
    assert ma.build_gate({}, **KW) is None
    assert fallbacks.counts()["memory_gate_unavailable"]["count"] == 1


def test_gate_with_a_measurement_builds_and_does_not_count():
    fallbacks.reset()
    gate = ma.build_gate({}, measured=(1000, 0, 1), **KW)
    assert gate is not None
    assert "memory_gate_unavailable" not in fallbacks.counts()


def test_latent_family_with_measured_geometry_does_not_count():
    fallbacks.reset()
    gate = ma.build_gate(LATENT, measured=(14 * 1024, 704 * 1024, 11), **KW)
    assert gate is not None
    assert "memory_gate_unavailable" not in fallbacks.counts()


def test_memory_plan_without_kv_geometry_counts_the_unknown_plan():
    fallbacks.reset()
    stub = SimpleNamespace(_memory_total_bytes=lambda: 128 * GIB, _config=LATENT)
    plan = Engine._memory_plan(stub, 16 * GIB, 0.0, None)
    assert plan is not None
    assert fallbacks.counts()["memory_plan_kv_unknown"]["count"] == 1


def test_memory_plan_with_kv_geometry_does_not_count():
    fallbacks.reset()
    config = {
        "text_config": {
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "hidden_size": 1024,
        }
    }
    stub = SimpleNamespace(_memory_total_bytes=lambda: 128 * GIB, _config=config)
    Engine._memory_plan(stub, 16 * GIB, 0.0, None)
    assert "memory_plan_kv_unknown" not in fallbacks.counts()
