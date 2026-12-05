"""The prefix-cache key of a LoRA row follows the adapter's content, not its name (APC audit #1)."""

from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.round_driver.lora import RowLoRABank


def _adapter(root, payload: bytes):
    root.mkdir(parents=True, exist_ok=True)
    (root / "adapter_config.json").write_text("{}")
    (root / "adapters.safetensors").write_bytes(payload)
    return str(root)


def _salt(bank, adapter):
    runner = BatchRunner.__new__(BatchRunner)
    runner.model = SimpleNamespace(language_model=SimpleNamespace(row_adapters=bank))
    runner.apc_semantic_hash = 7
    job = SimpleNamespace(
        salt=None, prompt_kwargs=None, adapter=adapter, cache_plan=None
    )
    return runner._driver_extra_hash(job)


def test_same_name_other_weights_is_another_key(tmp_path):
    bank = RowLoRABank(SimpleNamespace(), max_loras=2)
    bank.register_adapter("foo", _adapter(tmp_path / "a" / "foo", b"old weights"))
    before = _salt(bank, "foo")
    # a restart after the directory was retrained in place
    other = RowLoRABank(SimpleNamespace(), max_loras=2)
    other.register_adapter("foo", _adapter(tmp_path / "b" / "foo", b"new weights"))
    assert _salt(other, "foo") != before
    again = RowLoRABank(SimpleNamespace(), max_loras=2)
    again.register_adapter("foo", str(tmp_path / "a" / "foo"))
    assert _salt(again, "foo") == before  # unchanged content keeps its cache


def test_registering_a_name_at_a_new_path_follows_it(tmp_path):
    bank = RowLoRABank(SimpleNamespace(), max_loras=2)
    bank.register_adapter("foo", _adapter(tmp_path / "a" / "foo", b"one"))
    first = bank.adapter_digest("foo")
    bank.register_adapter("foo", _adapter(tmp_path / "b" / "foo", b"two"))
    assert bank.adapter_digest("foo") != first
