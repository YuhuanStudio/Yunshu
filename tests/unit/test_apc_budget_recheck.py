"""APC RAM budget recheck (RSI item-4 follow-up #1): the RAM tier is sized once at load with the
SSD-room probe, so an APC volume that frees AFTER load leaves the stale ``_MAX_GIB_NO_SSD`` = 32 GiB
ceiling -- and its ``tier // 2`` handoff bound -- in place forever (production 12-10: a 13-17 GiB
writer backlog under a 16 GiB bound, peak 95.7 GiB, swap 11.7 GB). ``Engine._recheck_apc_budget``
re-probes the room on the decode-step pressure path and drops the tier to the SSD budget the load
formula would have produced, shedding the excess to disk. These tests pin the decision table: the
drop fires only for the stale no-SSD case, an explicit user budget is never overridden, and it runs
once. The method is engine-side and best-effort, so it is exercised here against the exact slice of
``Engine`` it touches (no model load).
"""

from yunshu_engine import engine as engine_mod
from yunshu_engine.apc_manager import GIB, auto_memory_gb

TOTAL = 128 * GIB  # a 128 GiB machine
WEIGHTS = 20 * GIB  # a ~20 GiB checkpoint
STALE = 32 * GIB  # the _MAX_GIB_NO_SSD ceiling the stale budget carries
TARGET = int(
    auto_memory_gb(TOTAL, WEIGHTS, ssd_tier=True) * GIB
)  # the SSD-tier budget (1 GiB here)


class _FakeManager:
    def __init__(self, memory_max_bytes):
        self.memory_max_bytes = memory_max_bytes
        self.shed_calls = []

    def shed_ram(self, want_bytes):
        self.shed_calls.append(want_bytes)
        return want_bytes  # the real shed frees idle entries; the wiring is what is under test


class _FakeSettings:
    def __init__(self, overrides):
        self._o = overrides

    def get(self, key, *a, **kw):
        return self._o.get(key)


class _FakeEngine:
    """The slice of Engine that _recheck_apc_budget reads."""

    def __init__(self, *, ssd_at_load, room_ok, budget_gb=None, lowered=False):
        self._apc_backend = _FakeManager(
            STALE if budget_gb is None else int(budget_gb * GIB)
        )
        self._apc_ssd_at_load = ssd_at_load
        self._room_ok = room_ok
        self._apc_weights_bytes = WEIGHTS
        self._apc_budget_lowered = lowered

    def _apc_ssd_room_ok(self):
        return self._room_ok

    def _memory_total_bytes(self):
        return TOTAL


def _run(fake, monkeypatch, explicit=None):
    monkeypatch.setattr(
        engine_mod,
        "settings",
        _FakeSettings({} if explicit is None else {"YUNSHU_APC_MEMORY_GB": explicit}),
    )
    import yunshu_engine.engagement as engagement

    counted = []
    monkeypatch.setattr(
        engagement, "count", lambda name, *a, **kw: counted.append(name)
    )
    return engine_mod.Engine._recheck_apc_budget(fake), counted


def test_target_is_the_ssd_tier_budget():
    # sanity on the formula the recheck applies: the SSD tier is the small memory-first budget
    assert 0 < TARGET <= 1 * GIB < STALE


def test_lowers_stale_no_ssd_budget_when_disk_frees(monkeypatch):
    fake = _FakeEngine(ssd_at_load=False, room_ok=True)
    freed, counted = _run(fake, monkeypatch)
    assert fake._apc_backend.memory_max_bytes == TARGET
    assert fake._apc_backend.shed_calls == [STALE - TARGET]
    assert fake._apc_budget_lowered is True
    assert "apc_budget_rechecked" in counted
    assert freed == STALE - TARGET


def test_noop_when_ssd_was_usable_at_load(monkeypatch):
    fake = _FakeEngine(ssd_at_load=True, room_ok=True)
    freed, counted = _run(fake, monkeypatch)
    assert freed == 0
    assert fake._apc_backend.memory_max_bytes == STALE  # unchanged
    assert fake._apc_backend.shed_calls == []
    assert counted == []


def test_noop_when_disk_still_unusable(monkeypatch):
    fake = _FakeEngine(ssd_at_load=False, room_ok=False)
    freed, counted = _run(fake, monkeypatch)
    assert freed == 0
    assert fake._apc_backend.memory_max_bytes == STALE
    assert fake._apc_backend.shed_calls == []
    assert counted == []


def test_never_overrides_an_explicit_budget(monkeypatch):
    fake = _FakeEngine(ssd_at_load=False, room_ok=True)
    freed, counted = _run(fake, monkeypatch, explicit=8.0)
    assert freed == 0
    assert fake._apc_backend.memory_max_bytes == STALE
    assert fake._apc_backend.shed_calls == []
    assert counted == []


def test_runs_once(monkeypatch):
    fake = _FakeEngine(ssd_at_load=False, room_ok=True)
    _run(fake, monkeypatch)
    assert fake._apc_budget_lowered is True
    freed, _ = _run(fake, monkeypatch)  # second call is a no-op
    assert freed == 0
    assert len(fake._apc_backend.shed_calls) == 1  # shed exactly once


def test_noop_when_budget_already_at_or_below_target(monkeypatch):
    fake = _FakeEngine(
        ssd_at_load=False,
        room_ok=True,
        budget_gb=auto_memory_gb(TOTAL, WEIGHTS, ssd_tier=True),
    )
    freed, counted = _run(fake, monkeypatch)
    assert freed == 0
    assert fake._apc_backend.shed_calls == []
    assert counted == []


def test_noop_without_a_manager(monkeypatch):
    fake = _FakeEngine(ssd_at_load=False, room_ok=True)
    fake._apc_backend = None
    freed, counted = _run(fake, monkeypatch)
    assert freed == 0
    assert counted == []
