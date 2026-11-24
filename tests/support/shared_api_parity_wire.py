"""Shared helpers of test_api_parity_wire.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

CHECKS: dict[str, dict[str, object]] = {}


def registered_checks() -> dict[str, dict[str, object]]:
    """CHECKS after test_api_parity_wire has registered its probes.

    The registry is filled when that module is imported (its checks are defined there), so a consumer that
    runs alone must load it first; relying on pytest having collected it earlier made the structural guard
    in test_api_parity.py pass only in a full run."""
    import importlib

    importlib.import_module("tests.unit.test_api_parity_wire")
    return CHECKS
