"""A setting that changes the cached numbers is part of the prefix cache's namespace (B-144)."""

import pytest

from yunshu_engine import settings
from yunshu_engine.arch.inkling2.hooks import Inkling2Hooks
from yunshu_engine.arch.qwen35.hooks import Qwen35Hooks


@pytest.mark.parametrize(
    ("hooks", "name", "value", "key"),
    [
        (Inkling2Hooks, "YUNSHU_DECODE_ATTN_QUANT", "8", "decode_attn_quant"),
        (Qwen35Hooks, "YUNSHU_YARN_FACTOR", 4.0, "yarn_factor"),
    ],
)
def test_the_setting_changes_the_namespace_only_when_on(
    monkeypatch, hooks, name, value, key
):
    real = settings.get
    assert key not in hooks.fingerprint_extra(hooks.__new__(hooks))
    monkeypatch.setattr(settings, "get", lambda n: value if n == name else real(n))
    assert key in hooks.fingerprint_extra(hooks.__new__(hooks))
