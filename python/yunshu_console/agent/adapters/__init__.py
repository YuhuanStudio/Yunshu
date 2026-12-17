"""The harness adapters, one module each; ``registry()`` builds the set the console offers."""

from __future__ import annotations

from ..harness import Adapter


def registry() -> dict[str, Adapter]:
    from . import codex, dsh, opencode, pi

    adapters = [
        opencode.new_adapter(),
        codex.new_adapter(),
        pi.new_adapter(),
        dsh.new_adapter(),
    ]
    return {a.name: a for a in adapters}
