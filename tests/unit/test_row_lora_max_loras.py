"""Row 55: the round driver's adapter bank keeps at most YUNSHU_MAX_LORAS adapters loaded (LRU, in-use kept)."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.round_driver import lora  # noqa: E402


@pytest.fixture
def bank(monkeypatch):
    monkeypatch.setattr(lora, "_rank_scale", lambda path, adapter_id: (4, 1.0))
    monkeypatch.setattr(lora, "_read_adapter", lambda path, adapter_id: ({}, 4, 1.0))
    monkeypatch.setattr(lora.RowLoRABank, "_linear_modules", lambda self: {})
    b = lora.RowLoRABank(object(), max_loras=2)
    for name in "abc":
        b.register_adapter(name, f"/adapters/{name}")
    return b


def test_loading_a_third_adapter_unloads_the_least_recently_used(bank):
    bank.load_adapter("a")
    bank.load_adapter("b")
    bank.acquire_adapter("a")  # a is used again, so b is now the oldest
    bank.release_adapter("a")
    bank.load_adapter("c")
    assert set(bank.weights) == {"a", "c"}


def test_an_adapter_in_use_is_never_evicted(bank):
    bank.acquire_adapter("a")
    bank.acquire_adapter("b")
    with pytest.raises(RuntimeError, match="max_loras"):
        bank.load_adapter("c")
    assert set(bank.weights) == {"a", "b"}
