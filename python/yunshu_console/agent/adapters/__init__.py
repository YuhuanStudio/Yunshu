"""The harness adapters; ``registry()`` builds the set the console offers: the entries of the ACP table."""

from __future__ import annotations

from ..harness import Adapter


def registry() -> dict[str, Adapter]:
    from .acp import AcpAdapter
    from .acp_agents import AGENTS

    return {a.name: AcpAdapter(a) for a in AGENTS if not a.withheld}
