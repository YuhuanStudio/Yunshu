"""NAX coverage guard (docs/research/modv2/NAX_COVERAGE.md): a convertible projection must not stay stock.

``blocks.linear.convert`` is the one place dense quantized projections move onto the lane / NAX kernels. This builds the projection set of a
Qwen3.5-family block with the 27B's real names, bit widths and group sizes (small shapes) and requires that every projection
``blocks.linear.eligible`` accepts is converted, and that what stays is exactly the ineligible ones with a stated reason. The Flash-Next
skip list is pinned too: adding a skip pattern needs a reason here, and turning the Flash-Next dense conversion on by default (MODV2 slice K) fails
the last test so the matrix cell and the census are updated in the same commit."""

import json
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="needs Metal (the lane kernel's readiness is a device fact)",
)

ROOT = Path(__file__).resolve().parents[2]


def _qlinear(n, k, *, bits=4, group=64, scales=mx.bfloat16, biases=True):
    m = nn.QuantizedLinear(k, n, bias=False, group_size=group, bits=bits)
    m.scales = m.scales.astype(scales)
    m.biases = m.biases.astype(scales) if biases else None
    return m


class Block(nn.Module):
    def __init__(self, children: dict):
        super().__init__()
        for name, child in children.items():
            setattr(self, name, child)


def _toy():
    from yunshu_engine.blocks import linear

    if not linear.lane_qmm.ready():
        pytest.skip("lane matmul not certified on this device")
    layer = Block(
        {
            "q_proj": _qlinear(256, 128),
            "k_proj": _qlinear(64, 128, bits=5),
            "v_proj": _qlinear(64, 128),
            "o_proj": _qlinear(128, 256),
            "in_proj_a": _qlinear(48, 128, bits=5),  # a narrow GDN gate: untiled lane
            "gate_proj": _qlinear(512, 128),
            "down_proj": _qlinear(128, 512, bits=5),
            # ineligible on purpose: each has a reason `eligible` states
            "odd_rows": _qlinear(50, 128),  # n % 4
            "f16_scales": _qlinear(64, 128, scales=mx.float16),
            "group32_8bit": _qlinear(
                64, 128, group=32, bits=8
            ),  # the lane kernel reads 8-bit weights in groups of 64 only
        }
    )
    return Block({"layer": layer})


def test_every_eligible_projection_is_converted_and_the_rest_are_reasoned():
    from yunshu_engine.blocks import linear

    model = _toy()
    expected = {
        name for name, m in model.layer.children().items() if linear.eligible(m)
    }
    assert {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_a",
        "gate_proj",
        "down_proj",
    } <= expected
    report = linear.convert(model)
    stayed = {
        name
        for name, m in model.layer.children().items()
        if isinstance(m, nn.QuantizedLinear)
    }
    lane = {
        name
        for name, m in model.layer.children().items()
        if isinstance(m, linear.LaneLinear)
    }
    assert lane == expected
    assert report["converted"] == len(expected)
    assert not any(
        linear.eligible(model.layer[n]) for n in stayed
    )  # nothing convertible stayed stock
    assert {"odd_rows", "f16_scales"} <= stayed
    assert {s.split(".")[-1] for s in report["skipped"]} == stayed


# Flash-Next (qwen4_exp): modules the fused kernels read as raw quantized tensors stay unconverted (arch/qwen4/mtp.py DENSE_SKIP).
SKIP_REASONS = {
    "hyper_connection": "the fused hyper-connection kernels (tf_hc_forward) read the raw quantized tensors",
    "shared_expert": "the TF fused MoE kernels read the shared expert's tensors",
    "switch_mlp": "3-D expert tensors: gather_qmm / TF fused experts, not nn.QuantizedLinear",
    ".ple.": "per-layer-embedding projections read by the PLE kernels",
    ".mlp.gate": "the router (float / tiny N) read by the TF router kernel",
}


def test_flash_next_skip_patterns_each_have_a_reason():
    src = (ROOT / "python/yunshu_engine/arch/qwen4/mtp.py").read_text()
    line = next(l for l in src.splitlines() if l.startswith("DENSE_SKIP"))
    patterns = eval(line.split("=", 1)[1])  # noqa: S307 - a literal tuple of strings from our own file
    assert set(patterns) == set(SKIP_REASONS), (
        "a DENSE_SKIP pattern changed: state its reason in SKIP_REASONS and update NAX_COVERAGE.md"
    )


def test_flash_next_dense_conversion_is_still_off_by_default_the_recorded_gap():
    """Slice K turns it on: then flip nax_linear in the architecture column and the census in the same commit."""
    from yunshu_engine import settings

    assert settings.get_bool("YUNSHU_QWEN4_LANE") is False
    matrix = json.loads((ROOT / "python/yunshu_engine/path_matrix.json").read_text())
    assert matrix["architecture_columns"]["flashnext"]["nax_linear"]["s"] == "missing"
