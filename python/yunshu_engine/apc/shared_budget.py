"""The one RAM budget of the prefix caches of all loaded models (part of ``MemoryLedger``: ``ledger.caches``).

A cache may hold what the others leave. What it leaves follows from whose checkpoints it holds and who uses it:

* What only background work stored or read goes for anybody.
* A person's checkpoints stay while a person uses the cache (a stored turn, a hit or a running reply within
  ``YUNSHU_APC_CONVERSATION_IDLE_S``): background work takes none of them, another person's conversation what is beyond the
  cache's equal part. After that they go as well.

A cache drops whole checkpoints, so the sizes here are those of whole checkpoints: one that would take a person's part
below that stays, and if no room can be made without it, the new checkpoint is not kept in RAM. Background work follows the
same rule in its own cache, with one model alone as well.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from .. import settings

GIB = 1 << 30


class Cache(Protocol):
    """What the budget asks of a prefix cache (``YunshuAPCManager``)."""

    def own_max_bytes(self) -> int:
        """What it would take if it were the only one."""
        ...

    def held(self) -> Held:
        """What it held when last counted. Takes no lock."""
        ...

    def count_held(self) -> None: ...

    def give(self, want: int, keep: int | None) -> int:
        """Drop checkpoints for ``want`` bytes as ``Held.goes`` says; the bytes freed."""
        ...


@dataclass(frozen=True)
class Held:
    """The bytes a cache holds, and those of its checkpoints in the order they go."""

    nbytes: int = 0
    background: tuple[int, ...] = ()  # only background work stored or read them
    persons: tuple[int, ...] = ()

    def goes(self, want: int | None, keep: int | None) -> tuple[int, int]:
        """(how many go, the background ones first; bytes freed) for ``want`` bytes (None: as many as may). ``keep``: the
        bytes a person's checkpoints are not taken below; None: none of them goes."""
        n = freed = 0
        left = sum(self.persons)
        for i, size in enumerate((*self.background, *self.persons)):
            if want is not None and freed >= want:
                break
            if i >= len(self.background):
                if keep is None or left - size < keep:
                    break
                left -= size
            freed += size
            n += 1
        return n, freed


@dataclass
class Share:
    """One cache in the budget."""

    owner: str
    cache: Cache
    running: Callable[[], bool]  # a person's reply runs on its model
    budget: SharedBudget = field(repr=False)
    used: float = float("-inf")  # when a person last used it

    def note_use(self) -> None:
        self.used = self.budget.clock()

    def in_use(self) -> bool:
        if self.running():
            self.note_use()
        idle = float(settings.get("YUNSHU_APC_CONVERSATION_IDLE_S"))
        return self.budget.clock() - self.used <= idle

    def limit(self, *, background: bool) -> int | None:
        """What this cache may hold now; None: it shares with nobody."""
        shares = self.budget.shares()
        if len(shares) < 2:
            return None
        pool = self.budget.pool(shares)
        left = 0
        for s in shares:
            if s is not self:
                held = s.cache.held()
                keep = s._keeps(pool // len(shares), background)
                left += held.nbytes - held.goes(None, keep)[1]
        return max(0, pool - left)

    def free_room(self) -> int | None:
        """What nobody holds; None: it shares with nobody."""
        shares = self.budget.shares()
        if len(shares) < 2:
            return None
        return self.budget.pool(shares) - sum(s.cache.held().nbytes for s in shares)

    def claim(
        self, nbytes: int, *, background: bool, worth: Callable[[int], bool]
    ) -> None:
        """This cache is about to hold ``nbytes``, at most its ``limit``. The others give what the budget lacks for it, those
        nobody uses first. ``worth``: asked before they do, with the bytes they will give. MLX thread, no cache lock held."""
        shares = self.budget.shares()
        if len(shares) < 2:
            return
        pool = self.budget.pool(shares)
        held = sum(s.cache.held().nbytes for s in shares if s is not self)
        over = nbytes + held - pool
        if over <= 0 or not worth(over):
            return
        others = [(s.in_use(), s.used, s.owner, s) for s in shares if s is not self]
        for *_, s in sorted(others, key=lambda o: o[:3]):
            if over <= 0:
                return
            over -= s.cache.give(over, s._keeps(pool // len(shares), background))

    def _keeps(self, part: int, background: bool) -> int | None:
        """``Held.goes``' ``keep`` for a store of another cache."""
        if not self.in_use():
            return 0
        return None if background else part


class SharedBudget:
    def __init__(
        self, clock: Callable[[], float], weights_bytes: Callable[[], int]
    ) -> None:
        self.clock = clock
        self._weights = weights_bytes
        self._lock = threading.Lock()  # nothing is taken or asked under it
        self._shares: dict[str, Share] = {}

    def join(self, owner: str, cache: Cache, running: Callable[[], bool]) -> Share:
        share = Share(owner, cache, running, self)
        with self._lock:
            self._shares[owner] = share
            shares = list(self._shares.values())
        if len(shares) == 2:  # one alone does not count
            for s in shares:
                s.cache.count_held()
        return share

    def leave(self, owner: str) -> None:
        with self._lock:
            self._shares.pop(owner, None)

    def shares(self) -> list[Share]:
        with self._lock:
            return list(self._shares.values())

    def pool(self, shares: list[Share]) -> int:
        """The budget of all caches together. Never less than the largest would have alone, nor than the 1 GiB each has with
        an SSD behind it; beyond that ``YUNSHU_APC_MEMORY_GB``, or what the Mac has left beside the weights of all models."""
        from ..apc_manager import auto_memory_gb, total_memory_bytes

        own = [s.cache.own_max_bytes() for s in shares]
        asked = settings.get("YUNSHU_APC_MEMORY_GB")
        if asked is not None:
            room = int(float(asked) * GIB)
        else:
            beside = auto_memory_gb(
                total_memory_bytes(), self._weights(), ssd_tier=False
            )
            room = max(int(beside * GIB), sum(min(n, GIB) for n in own))
        return min(sum(own), max(*own, room))
