"""Each tiny checkpoint carries exactly one layer trait, and the tiny_layer cells select on that trait."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import runner  # noqa: E402
from yunshu_verify.sources.models import load_catalog  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402

LAYER = {"layer_generic", "layer_packed"}
NAMED = {
    "tiny-generic",
    "tiny-qwen35",
    "tiny-gemma4",
    "tiny-glm5",
    "tiny-dsv4",
    "tiny-flashnext",
    "tiny-minicpm5",
}
EXPECTED = {
    "tiny-generic": "layer_generic",
    "tiny-gemma4": "layer_generic",
    "tiny-glm5": "layer_generic",
    "tiny-dsv4": "layer_generic",
    "tiny-minicpm5": "layer_generic",
    "tiny-qwen35": "layer_packed",
    "tiny-flashnext": "layer_packed",
}
CELLS = {c.id: c for c in load_cells()}


def _tiny_rows():
    return [r for r in load_catalog() if r["id"] in NAMED]


@pytest.mark.parametrize("row", _tiny_rows(), ids=lambda r: r["id"])
def test_named_tiny_row_has_exactly_one_layer_trait(row):
    traits = set(row["traits"]) & LAYER
    assert len(traits) == 1, f"{row['id']} carries {sorted(traits)}"


@pytest.mark.parametrize("row", _tiny_rows(), ids=lambda r: r["id"])
def test_named_tiny_row_carries_the_pinned_layer_trait(row):
    assert EXPECTED[row["id"]] in row["traits"]


@pytest.mark.parametrize("row", _tiny_rows(), ids=lambda r: r["id"])
def test_tiny_layer_cells_select_on_the_row_trait(row):
    traits = set(row["traits"])
    plan = runner.select(
        list(CELLS.values()), target="server", traits=traits, tier="merge"
    )
    ran = {c.id for c in plan.run}
    want = "tiny_layer_generic" if "layer_generic" in traits else "tiny_layer_packed"
    other = (
        "tiny_layer_packed" if want == "tiny_layer_generic" else "tiny_layer_generic"
    )
    assert want in ran
    assert other not in ran


def test_tiny_layer_cells_parse_with_their_requires():
    assert set(CELLS["tiny_layer_generic"].requires) == {"tiny", "layer_generic"}
    assert set(CELLS["tiny_layer_packed"].requires) == {"tiny", "layer_packed"}
    assert CELLS["tiny_layer_generic"].cost == 1
    assert CELLS["tiny_layer_packed"].cost == 1


# The layer a checkpoint serves on is the engine's choice from its model type (arch registry: the Qwen3.5 and Flash-Next families have their own
# packed layers, everything else is the generic or dense path), so the catalog's layer traits are checked against it, not trusted by hand.
PACKED_ARCHS = {"qwen35", "qwen4"}
# a plain Qwen3 text decoder is claimed by the dense layer (round_driver/dense.py ``unsupported``: structure, not model type), which does not stack
# decoder layers (kernels/layer_rows is installed by the generic layer only)
DENSE_PLAN = {"tiny-qwen3dense"}


def _planned_layer(row: dict) -> str:
    from yunshu_engine.arch import registry

    if registry.resolve(row["family"]) in PACKED_ARCHS:
        return "packed"
    return "dense" if row["id"] in DENSE_PLAN else "generic"


@pytest.mark.parametrize(
    "row",
    [r for r in load_catalog() if "tiny" in r.get("traits", []) and r.get("family")],
    ids=lambda r: r["id"],
)
def test_the_layer_traits_of_a_tiny_row_equal_the_layer_the_engine_plans(row):
    traits = set(row["traits"])
    plan = _planned_layer(row)
    if "layer_packed" in traits or plan == "packed":
        assert ("layer_packed" in traits) == (plan == "packed"), row["id"]
    # generic_layer (cells of generic-layer-only kernels) is exactly the rows whose plan is the generic layer
    assert ("generic_layer" in traits) == (plan == "generic"), row["id"]
