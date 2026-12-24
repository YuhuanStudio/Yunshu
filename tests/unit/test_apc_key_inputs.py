"""The inventory of the prefix-cache key (B-144): a new input or a new lossy setting fails here until it is listed."""

import inspect
import re

import pytest

from yunshu_engine import settings
from yunshu_engine.apc import key_settings

SOURCES = {}


def _source(obj) -> str:
    return SOURCES.setdefault(obj, inspect.getsource(obj))


def test_every_lossy_setting_is_in_the_inventory():
    text = inspect.getsource(settings)
    lossy = {
        m.group(1)
        for m in re.finditer(r'^_add\("(YUNSHU_[A-Z0-9_]+)".*$', text, re.M)
        if "lossy" in m.group(0).lower()
    }
    listed = set(key_settings.KEYED_WHEN_SET) | set(key_settings.KEYED_ELSEWHERE)
    assert lossy - listed == set(), "say how these reach the cache key"
    for name in listed:
        settings.get(name)  # gone settings leave the inventory


def test_only_non_default_values_change_the_namespace(monkeypatch):
    assert key_settings.numeric_settings_key() == {}
    real = settings.get
    for name, value in (
        ("YUNSHU_QUANT_MODE", "mxfp4"),
        ("YUNSHU_MLX_INT8_QMM", "on"),
        ("YUNSHU_SDPA_CHUNK", True),
        ("YUNSHU_APC_WARM", "int8"),
    ):
        monkeypatch.setattr(settings, "get", lambda n: value if n == name else real(n))
        assert key_settings.numeric_settings_key() == {name: str(value)}


def test_the_row_salt_takes_exactly_these_inputs():
    pytest.importorskip("mlx.core")
    from yunshu_engine.batch_runner import BatchRunner
    from yunshu_engine.round_driver.driver import RoundDriver

    assert list(inspect.signature(RoundDriver.apc_salt).parameters) == [
        "self",
        "extra_hash",
        "drafting",
        "ngram",
    ]
    read = set(re.findall(r"job\.([a-z_]+)", _source(BatchRunner._driver_extra_hash)))
    assert read == {"salt", "prompt_kwargs", "adapter", "cache_salt", "cache_plan"}


def test_the_namespace_takes_exactly_these_inputs():
    pytest.importorskip("mlx.core")
    from yunshu_engine.engine import Engine

    keys = set(re.findall(r'"([a-z_]+)":', _source(Engine._apc_disk_namespace)))
    assert keys == {
        "estream_prune",
        "estream_prune_mode",
        "estream_prune_criterion",
        "kv_precision",
        "yarn",  # a checkpoint whose YaRN window is untruncated computes other values
        "apc_adapter_schema",
        "apc_layout",
        "prefill_kernel",
        "shared_prefix_invariant",
    }
