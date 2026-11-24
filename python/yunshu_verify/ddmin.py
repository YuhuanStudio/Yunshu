"""Zeller delta debugging over the cells that run before a failing cell. Pure: no I/O, no randomness.

The owner runs ``next()`` (a subset of earlier cell ids to run before the failing cell X, X last), runs it, and calls
``report(fails)``. When ``next()`` returns None the search is done and ``minimal`` is the 1-minimal failing subset.
"""

from __future__ import annotations

from collections.abc import Generator


def _split(items: list[str], n: int) -> list[list[str]]:
    size, extra = divmod(len(items), n)
    chunks, start = [], 0
    for i in range(n):
        end = start + size + (1 if i < extra else 0)
        chunks.append(items[start:end])
        start = end
    return chunks


def _shrunk(old: list[str], new: list[str]) -> list[str]:
    """A reduction step must make the failing set strictly smaller; otherwise the search would loop forever without yielding."""
    if len(new) >= len(old):
        raise RuntimeError(
            f"ddmin made no progress: {len(old)} -> {len(new)} cells (a reduction step kept the whole set)"
        )
    return new


class DDMin:
    def __init__(self, prefix: list[str]) -> None:
        self._prefix = list(prefix)
        self._seen: dict[tuple[str, ...], bool] = {}
        self._minimal: list[str] | None = None
        self._gen = self._search()
        self._pending: list[str] | None = next(self._gen)

    def next(self) -> list[str] | None:
        return self._pending

    def report(self, fails: bool) -> None:
        if self._pending is None:
            raise RuntimeError("report() without a pending candidate")
        try:
            self._pending = self._gen.send(bool(fails))
        except StopIteration:
            self._pending = None

    @property
    def minimal(self) -> list[str]:
        if self._minimal is None:
            raise RuntimeError("search not finished")
        return list(self._minimal)

    def _test(self, cand: list[str]) -> Generator[list[str], bool, bool]:
        key = tuple(cand)
        if key not in self._seen:
            self._seen[key] = yield cand
        return self._seen[key]

    def _search(self) -> Generator[list[str], bool]:
        if not (yield from self._test(list(self._prefix))):
            self._minimal = []
            return
        current, n = list(self._prefix), 2
        while len(current) >= 2:
            n = min(n, len(current))
            chunks = _split(current, n)
            reduced = False
            for chunk in chunks:
                if (yield from self._test(chunk)):
                    current, n, reduced = _shrunk(current, chunk), 2, True
                    break
            if not reduced:
                for i in range(len(chunks)):
                    complement = [
                        c for j, ch in enumerate(chunks) if j != i for c in ch
                    ]
                    if (yield from self._test(complement)):
                        current, n, reduced = (
                            _shrunk(current, complement),
                            max(n - 1, 2),
                            True,
                        )
                        break
            if not reduced:
                if n >= len(current):
                    break
                n = min(2 * n, len(current))
        self._minimal = current
