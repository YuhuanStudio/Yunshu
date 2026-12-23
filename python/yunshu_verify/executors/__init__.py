"""Executors: the few generic ways a cell can run. A new test is data for one of these, not a new script.

An executor module registers ``run(cell, ctx) -> Outcome | None`` (``None`` means PASS) and may register
``validate(cell)`` that raises ``ValueError`` for a malformed spec; the guard test lints every cell with it, so a
typo fails on CPU in seconds rather than in a server session. A failed check raises ``Fail`` (status FAIL); any other
exception is a tool or environment problem and is recorded as INFRA, never as a pass.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..spec import Cell


class Fail(AssertionError):  # noqa: N818
    """A check of the cell did not hold."""


class TooFewTokens(RuntimeError):  # noqa: N818
    """A decode-rate cell's generation stopped short of its token floor: the MODEL ended the reply (Qwen3-Omni answers a ~30K prompt in 4-5 tokens on every engine), so no rate can be
    measured. Not a failure of the engine under test: recorded as INFRA ("too few tokens: model stopped"), never FAIL or a missing metric."""


@dataclass
class Outcome:
    status: str = "PASS"
    reasons: list[str] = field(default_factory=list)
    metrics: list[dict] = field(
        default_factory=list
    )  # {"name", "value", "unit", ...} rows of the metrics table
    evidence: dict = field(
        default_factory=dict
    )  # small summary stored with the cell (no raw captures)


@dataclass
class Ctx:
    """What a running cell can touch. ``client`` is an httpx-style client (in-process app or a served model)."""

    client: Any = None
    model: dict | None = (
        None  # catalog entry of the served model; None for the in-process app
    )
    items: Callable[[Cell], list] = (
        lambda cell: []
    )  # manifest items the cell covers (generated checks read these)
    vars: dict = field(
        default_factory=dict
    )  # values a spec can use as ${name} (e.g. the path of a fixture)
    notes: dict = field(default_factory=dict)  # shared across the cells of one session


MODULES = (
    "http_case",
    "settings_contract",
    "cli_help",
    "frontend",
    "reasoning_split",
    "card_probe",
    "tool_parse",
    "identity",
    "error_sweep",
    "speed",
    "golden",
    "capmatrix",
    "sdk_case",
    "modality",
    "chat_contract",
    "memory_ladder",
    "round_profile",
    "probe",
    "needle",
    "quality_eval",
    "ws_case",
    "stream_client_case",
    "long_ladder",
    "apc_fork",
    "soak",
    "agent_session",
    "agent_eval",
    "restart_case",
    "compact_history",
    "engagement_case",
    "proxy",
    "declp",
    "agentic",
    "modal",
    "op_parity",
    "idle_neighbour",
)
_RUN: dict[str, Callable] = {}
_VALIDATE: dict[str, Callable] = {}


def register(kind: str, run: Callable, validate: Callable | None = None) -> None:
    _RUN[kind] = run
    if validate:
        _VALIDATE[kind] = validate


def _load() -> None:
    for m in MODULES:
        importlib.import_module(f"{__name__}.{m}")


def executor(kind: str) -> Callable:
    _load()
    if kind not in _RUN:
        raise KeyError(f"no executor named {kind!r}; known: {sorted(_RUN)}")
    return _RUN[kind]


def lint(cell: Cell) -> list[str]:
    """Problems with a cell that can be found without running it."""
    _load()
    if cell.kind not in _RUN:
        return [f"{cell.id}: unknown executor {cell.kind!r}"]
    try:
        _VALIDATE.get(cell.kind, lambda c: None)(cell)
    except ValueError as exc:
        return [f"{cell.id}: {exc}"]
    return []
