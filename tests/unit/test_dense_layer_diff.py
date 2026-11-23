"""The per-layer diff probe: on a tiny model the dense batch equals the model's own forward at every stage (CPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import dense_layer_diff as probe  # noqa: E402

from tests.unit.test_round_driver_dense import cpu_device, tiny_dense  # noqa: E402, F401


def test_dense_batch_matches_the_model_stage_by_stage_on_a_tiny_model():
    model = tiny_dense()
    ids = [4 + (7 * i) % 50 for i in range(24)]
    rows = probe.compare(model, ids, [9, 21, 30])
    for row in rows:
        for layer in row["layers"]:
            assert max(layer["attn"], layer["mlp"], layer["resid"]) < 1e-4, layer
        assert row["logits"] < 1e-4


def test_the_probe_reports_a_stage_that_differs(monkeypatch):
    """A wrong RoPE base in the dense batch shows up in the first layer's attention output."""
    model = tiny_dense()
    ids = [4 + (7 * i) % 50 for i in range(24)]
    from yunshu_engine.blocks import attn_plain

    original = attn_plain.slot_attention

    def shifted(attn, h, i, plan, slots, linear, kernel):
        plan.n0 = plan.n0 + 1  # off-by-one position: RoPE offset (and key write) shifts
        plan.offsets = plan.offsets + 1
        return original(attn, h, i, plan, slots, linear, kernel)

    monkeypatch.setattr(attn_plain, "slot_attention", shifted)
    rows = probe.compare(model, ids, [9])
    assert rows[0]["layers"][0]["attn"] > 1e-3
