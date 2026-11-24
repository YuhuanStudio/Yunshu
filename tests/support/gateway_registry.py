"""The per-test EngineRegistry a gateway app serves.

The gateway keeps no process-global engine: ``create_app()`` builds ``app.state.registry``. Tests get one
registry per test (the autouse fixture in tests/unit/conftest.py); ``create_app()`` returns that same object,
so ``set_engine(...)`` before or after building the app reaches the app.
"""

import pytest

from yunshu_gateway.registry import EngineRegistry

_CURRENT: list[EngineRegistry] = []


def registry() -> EngineRegistry:
    """The current test's registry."""
    if not _CURRENT:
        _CURRENT.append(EngineRegistry())
    return _CURRENT[-1]


def set_engine(engine, display_id: str | None = None) -> None:
    registry().set_engine(engine, display_id)


@pytest.fixture
def gateway_registry(monkeypatch):
    """A fresh EngineRegistry for the test; ``yunshu_gateway.main.EngineRegistry`` returns it."""
    reg = EngineRegistry()
    _CURRENT.append(reg)
    monkeypatch.setattr("yunshu_gateway.main.EngineRegistry", lambda: reg)
    try:
        yield reg
    finally:
        _CURRENT.remove(reg)


def fake_request(**attrs):
    """A stand-in for a Starlette Request whose app carries the test's registry (for calling handlers directly)."""
    from types import SimpleNamespace

    base = {
        "app": SimpleNamespace(state=SimpleNamespace(registry=registry())),
        "headers": {},
        "state": SimpleNamespace(),
    }
    base.update(attrs)
    return SimpleNamespace(**base)
