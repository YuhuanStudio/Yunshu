"""The `kv_int8` catalog trait is the serving adapter's own capability, not a hand-set proxy: a chat row carries it exactly when the adapter the
engine serves that family on holds int8 KV (``FamilyAdapter.caps.kv_int8``; the load refuses int8 KV on a layer without it)."""

from __future__ import annotations

import pytest

from yunshu_verify.sources.models import load_catalog


def _adapter_name(family: str) -> str:
    from yunshu_engine.arch import registry

    arch = registry.resolve(family)
    if arch == "qwen4":
        return "flash_next"
    if arch == "qwen35":
        return "qwen3_5"
    return "generic"  # dense and generic both hold int8 KV; the trait follows the capability of the family's layer


ROWS = [r for r in load_catalog() if "chat" in r.get("traits", []) and r.get("family")]


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["id"])
def test_kv_int8_trait_equals_the_adapter_capability(row):
    from yunshu_engine.arch import registry

    want = registry.adapter(_adapter_name(row["family"])).caps.kv_int8
    assert ("kv_int8" in row["traits"]) == want, row["id"]


def test_the_two_layer_kinds_differ_in_the_capability_the_trait_follows():
    from yunshu_engine.arch import registry

    assert not registry.adapter("flash_next").caps.kv_int8
    assert registry.adapter("qwen3_5").caps.kv_int8


# constrained decoding (llguidance token masks, jump-forward, the grammar prewarm) is a driver feature, not a layer one: the round driver declares
# its ``guide`` pipeline blocker for every layer, so every chat row of the catalog serves guided rows
def test_every_layer_serves_guided_rows_through_the_one_driver():
    from yunshu_engine.round_driver import driver as dm

    assert "guide" in dm.PIPELINE_BLOCKERS


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["id"])
def test_constrained_trait_is_on_every_chat_row(row):
    assert "constrained" in row["traits"], row["id"]
