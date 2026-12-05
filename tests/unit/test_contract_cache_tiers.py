"""``yunshu.contract.cache_tiers``: every served model, text-only included, has the APC (RAM, then the SSD tier when
YUNSHU_APC_DISK is on); the removed text-engine SSD cache is never advertised."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine import capability_contract, settings


def _card(kind):
    return SimpleNamespace(kind=kind, prefix_cache={"supported": True, "kind": "apc"})


@pytest.mark.parametrize("kind", ["chat", "vlm", "omni"])
def test_an_apc_disk_tier_is_listed_for_every_text_kind(monkeypatch, kind):
    monkeypatch.setattr(
        settings, "get_bool", lambda name, *a: name == "YUNSHU_APC_DISK"
    )
    assert capability_contract._cache_tiers(_card(kind)) == [
        {"tier": "ram", "kind": "apc"},
        {"tier": "ssd", "kind": "apc"},
    ]


def test_no_ssd_tier_when_the_disk_tier_is_off(monkeypatch):
    monkeypatch.setattr(settings, "get_bool", lambda name, *a: False)
    assert capability_contract._cache_tiers(_card("chat")) == [
        {"tier": "ram", "kind": "apc"}
    ]
