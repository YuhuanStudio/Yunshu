"""Bounded host metadata for APC lifecycle; no cache tensors or token ids retained."""

from __future__ import annotations

import collections
import contextlib
import time

_AUTO = object()


class Observation:
    def __init__(self):
        self.events = collections.deque(maxlen=512)
        self.hits = collections.OrderedDict()
        self.request_id = None
        self.reason = "superseded"
        self.serial = 0

    def event(self, action, key, tokens, tier, reason, request_id=_AUTO, device=None):
        self.serial += 1
        self.events.append(
            {
                "id": self.serial,
                "t": time.time(),
                "action": action,
                "entry_id": str(key),
                "tokens": tokens,
                "tier": tier,
                "reason": reason,
                "request_id": self.request_id if request_id is _AUTO else request_id,
                **({"device": device} if device else {}),
            }
        )

    def hit(self, key):
        count, _ = self.hits.pop(key, (0, None))
        self.hits[key] = (count + 1, time.time())
        while len(self.hits) > 4096:
            self.hits.popitem(last=False)

    def row(self, key, namespace, tokens, logical, physical, tier):
        hits, last = self.hits.get(key, (0, None))
        return {
            "id": str(key),
            "namespace": str(namespace),
            "tokens": tokens,
            "bytes_logical": logical,
            "bytes_physical": physical,
            "tier": tier,
            "last_hit": last,
            "hits": hits,
        }


CONSOLE_REQUEST_CAP = 512


def register_console_request(pending, ids, request_id) -> None:
    """Queue ``request_id`` under its prompt ids before the row is added to the round driver.

    The APC's ``checkpoint_lengths(begin=True)`` pops the oldest id queued for these ids and
    makes it the observation's request link, so the checkpoints the row writes (and their
    lifecycle events) name their request. Without this queue every event is unlinked.
    """
    pending.setdefault(tuple(ids), collections.deque()).append(request_id)
    while len(pending) > CONSOLE_REQUEST_CAP:
        pending.popitem(last=False)


def release_console_request(pending, ids, request_id) -> None:
    """Forget a registration the APC did not consume (the row failed before its plan)."""
    key = tuple(ids)
    queue = pending.get(key)
    if queue is None:
        return
    with contextlib.suppress(ValueError):
        queue.remove(request_id)
    if not queue:
        pending.pop(key, None)


_MISSING = object()


class ObservedCache(collections.OrderedDict):
    def __init__(self, observation, spill=None, protect=None):
        super().__init__()
        self.observation = observation
        self.spill = spill
        # SPEC-66: an advisory guard (callable key -> bool). Eviction (popitem(last=False))
        # takes the first UNPROTECTED key instead of the front, so the newest checkpoint of an
        # active conversation is the last thing budget eviction takes, not the first. When
        # every entry is protected the SHORTEST goes (the oldest of equals): the eviction loop
        # always makes progress, and a long conversation waiting on its sub-agents is not the
        # one thrown out for being the oldest (B-143).
        self.protect = protect
        # set while the whole tier is being emptied: the caller's order stands (the newest goes to the writer first)
        self.draining = False
        # () -> bool: more entries than the count limit, so the one just stored is already in the table
        self.over_count = None
        self.last_access_key = None

    def move_to_end(self, key, last=True):
        super().move_to_end(key, last=last)
        if last:
            self.last_access_key = key

    def protected_to_back(self) -> None:
        """Move the protected entries behind the others (their order kept), so the front entry is the one eviction takes:
        a caller that sizes the front before popping it then counts what it frees."""
        if self.protect is None:
            return
        try:
            for key in [k for k in self if self.protect(k)]:
                self.move_to_end(key)
        except Exception:
            pass  # the guard is advisory: never break eviction over it
        self._victim_to_front()

    def _victim_to_front(self) -> None:
        """The entry eviction takes next: the first unprotected one, else the shortest."""
        if self.protect is None or self.draining or len(self) < 2:
            return
        try:
            victim = next((k for k in self if not self.protect(k)), None)
            if victim is None:
                # not the one just stored when it is in the table (the count pass). The byte pass runs before it is,
                # and there the last entry is another conversation's
                over = self.over_count is not None and self.over_count()
                pool = list(self)[:-1] if over else self
                victim = min(pool, key=lambda k: len(self[k].token_ids))
            if victim != next(iter(self)):
                super().move_to_end(victim, last=False)
        except Exception:
            pass  # the guard is advisory: never break eviction over it

    def popitem(self, last=True):
        if not last:
            self._victim_to_front()
        key, entry = super().popitem(last=last)
        self.observation.event(
            "eviction",
            key,
            len(entry.token_ids),
            "ram",
            "memory_pressure"
            if self.observation.reason == "memory_pressure"
            else "lru",
        )
        if not last and self.spill is not None:
            self.spill(key, entry)
        return key, entry

    def pop(self, key, default=_MISSING):
        entry = super().pop(key) if default is _MISSING else super().pop(key, default)
        if default is _MISSING or entry is not default:
            self.observation.event(
                "eviction", key, len(entry.token_ids), "ram", self.observation.reason
            )
        return entry

    def clear(self):
        for key, entry in self.items():
            self.observation.event(
                "eviction", key, len(entry.token_ids), "ram", "admin_clear"
            )
        super().clear()


def disk_event(store, action, key, tokens, reason):
    """Cold storage operations append metadata only; no tensor or file reads."""
    owner = getattr(store, "owner", None) or store
    observation = getattr(owner, "observation", None)
    if observation is None:
        return
    origin = getattr(owner, "event_origin", None)
    request_id = origin(key) if origin else None
    observation.event(
        action,
        key,
        tokens,
        "ssd",
        reason,
        request_id=request_id,
        device=getattr(store, "name", None),
    )
