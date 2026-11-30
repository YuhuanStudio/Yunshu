"""Per-row arguments of a stacked decoder-layer call (stdlib only).

A decoder layer run ONCE over R decode rows stacked on the batch axis (``kernels.layer_rows``) cannot stack what is
different per row: the row's cache, its attention mask, the keys / values a shared-KV layer reads, its rope offset. Those
travel as one ``Rows`` object (one entry per row); the layer hands them unchanged to its attention, which splits them
(``BlockedAttention`` -> ``block.native_rows``), and what the attention returns per row comes back the same way.
"""

from __future__ import annotations

from typing import Any


class Rows:
    __slots__ = ("items",)

    def __init__(self, items: list[Any]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)


def has_rows(args: tuple, kwargs: dict) -> bool:
    return any(isinstance(a, Rows) for a in args) or any(
        isinstance(v, Rows) for v in kwargs.values()
    )
