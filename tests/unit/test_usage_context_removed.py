"""The tenant token-billing box had no producer (new_billing_box: zero callers), so the
record_billed_tokens calls in the routers were permanent no-ops. Keep it deleted."""

import importlib

import pytest


def test_usage_context_module_is_gone():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("yunshu_gateway.usage_context")


def test_routers_do_not_reference_it():
    # every gateway module, imported: none exposes the billing no-op any more
    import pkgutil

    import yunshu_gateway

    for m in pkgutil.walk_packages(yunshu_gateway.__path__, "yunshu_gateway."):
        mod = importlib.import_module(m.name)
        assert not hasattr(mod, "record_billed_tokens"), m.name
