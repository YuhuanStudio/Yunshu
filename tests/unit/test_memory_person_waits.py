"""What a person who waits meets on Macs of different sizes: no decision may be worse than before the one memory reading
(B-542, review H92).

``before`` is the old rule, written out: everything is judged by free + inactive pages. The rows marked "read" are page
counts of real Macs (vm_stat, 2026-12-23 and 24); the others are stated models of a Mac."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from yunshu_engine import memory_admission as ma
from yunshu_engine import model_manager
from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.memory_ledger import Kind, MemoryLedger
from yunshu_engine.model_manager import ModelManager, ModelType
from yunshu_engine.serving.work_scheduler import Presence

GIB = 1 << 30


@dataclass(frozen=True)
class Mac:
    name: str
    total: float
    available: float
    unclaimed: float
    ours: float  # our idle model
    request: float  # GiB a turn after a pause needs

    @property
    def host(self) -> ma.HostMemory:
        a, u, o = (int(x * GIB) for x in (self.available, self.unclaimed, self.ours))
        return ma.HostMemory(int(self.total * GIB), a, 0, 1, u, o)

    @property
    def reserve(self) -> int:
        return ma.default_reserve_bytes(int(self.total * GIB))


def _read(name, total, ours, request, *, free, spec, inactive, file, purge) -> Mac:
    """From the counts vm_stat prints ("Pages free" is without the speculative ones), by the real functions."""
    stats = ma._VMStats64(
        free_count=free + spec,
        speculative_count=spec,
        inactive_count=inactive,
        external_page_count=file,
        purgeable_count=purge,
    )
    with pytest.MonkeyPatch.context() as m:
        m.setattr(ma, "_vm_pages", lambda: (stats, 16384))
        available, unclaimed = ma.available_bytes(), ma.unclaimed_bytes()
    return Mac(name, total, available / GIB, unclaimed / GIB, ours, request)


MACS = [
    _read("128 GB, read: mostly file cache", 128, 36, 41,
          free=674198, spec=718, inactive=3606239, file=3621833, purge=2282),
    _read("128 GB, read: nothing loaded", 128, 0, 41,
          free=3346774, spec=7679, inactive=3429781, file=3480208, purge=5891),
    _read("36 GB, read: nothing loaded", 36, 0, 3,
          free=1494817, spec=55973, inactive=288168, file=282317, purge=7168),
    Mac("36 GB, read by the probe: 6 GiB idle for 45 s", 36, 25.84, 22.16, 6, 23),
    Mac("128 GB, 12-23 beside a job", 128, 75, 25, 36, 41),
    Mac("128 GB, full of other programs", 128, 20, 3, 22, 6),
    Mac("32 GB, a chat model and a browser", 32, 9, 2.5, 18, 3),
    Mac("16 GB, a small model and a browser", 16, 5, 2, 5.5, 2),
]  # fmt: skip
macs = pytest.mark.parametrize("mac", MACS, ids=lambda m: m.name)


def _gate(mac: Mac) -> ma.MemoryGate:
    gate = ma.MemoryGate(
        kv_per_token=1 << 20,
        act_per_token=1 << 10,
        reserve_bytes=mac.reserve,
        ceiling_free=lambda: None,
        read=lambda: mac.host,
        ttl_s=0.0,
    )
    return gate


@macs
def test_admission_after_a_pause(mac):
    """Served at once wherever it was, whatever of ours could go; and nothing is asked to go for a little."""
    need = int(mac.request * GIB * (1 + ma.ESTIMATE_MARGIN))
    gate = _gate(mac)
    before = need <= mac.available * GIB
    now = gate.decide(int(mac.request * GIB), 0, False)
    assert now.admit is before is True

    asked = []
    ledger = MemoryLedger(read=lambda: mac.host)
    ledger.unload_idle_models = lambda missing, least: asked.append((missing(), least))
    ledger.go_for(gate, int(mac.request * GIB), lambda: True, committed=0)
    missing = need - int(max(mac.unclaimed, mac.available - mac.ours) * GIB)
    if missing < ma.COMPRESS_FREELY_BYTES:
        assert asked == []
    else:
        ((amount, least),) = asked
        assert least is None and abs(amount - missing) <= 1


@macs
def test_the_first_chunk_of_an_admitted_turn(mac):
    """It was judged by a stricter reading than its admission and ended with a 503 (review H92 P1a)."""
    r = BatchRunner.__new__(BatchRunner)
    gate = r.memory_gate = _gate(mac)
    r.ledger, r.apc_manager = MemoryLedger(), None
    need = int(mac.request * GIB)
    gate.chunk_workspace = lambda tokens, context: need
    assert gate.decide(need, 0, False).admit
    handle = SimpleNamespace(priority=0)
    row = SimpleNamespace(
        req=SimpleNamespace(ids=[0] * 8192, handle=handle),
        done=4096,
        memory_wait_until=0.0,
    )
    assert r._chunk_refusal(row, 2048) is None


@macs
@pytest.mark.parametrize("level", [ma.LEVEL_NORMAL, ma.LEVEL_WARN])
def test_the_conversation_cache_survives_a_pause(mac, level):
    """An idle Mac gave the RAM cache away every 30 s because its own model was taken off the reading (P2b)."""
    gate = _gate(mac)
    host = mac.host
    gate._read = lambda: ma.HostMemory(
        host.total, host.available, 0, level, host.unclaimed, host.own_idle
    )
    before = max(0, mac.reserve - int(mac.available * GIB))
    assert gate.pressure_shortfall() == before


@macs
def test_a_long_turn_keeps_its_checkpoint(mac):
    """``would_refuse`` decides whether a turn is served without storing its checkpoint (P2c)."""
    ledger = MemoryLedger(read=lambda: mac.host)
    assert not ledger.would_refuse(int(mac.request * GIB), 0, False, host=_gate(mac))


@macs
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("size", [1.5, 0.45, 1.0])
def test_loading_a_second_model(mac, size, pinned, monkeypatch):
    """``size``: 1.5 GiB (speech), or that share of all that can be handed out. The chat model goes only when the load
    or the new model's first request needs it, or when most of it would be compressed instead; a pinned one never. The load does not wait.

    Here a line may differ from the old rule on purpose: it kept both and compressed most of the chat model. The expected
    value is the rule's own formula, so this shows the wiring, not that ``UNLOAD_SHARE`` is right; that is a choice."""
    if not mac.ours:
        pytest.skip("no model is loaded")
    presence = Presence()
    monkeypatch.setattr(model_manager, "PRESENCE", presence)
    monkeypatch.setattr(model_manager, "IDLE_WAIT_S", 60.0)  # a wait would time out
    new = int((size if size == 1.5 else size * mac.available) * GIB)
    ledger = MemoryLedger(read=lambda: mac.host, active_bytes=lambda: 0)
    monkeypatch.setattr(ledger, "ceiling_free", lambda: None)
    monkeypatch.setattr(ledger, "reclaimable_bytes", lambda: 0)
    monkeypatch.setattr(model_manager, "get_ledger", lambda: ledger)
    manager = ModelManager(max_memory_bytes=None, kv_reserve_ratio=0.0)
    gone = []

    async def unload(model_id, force=False):
        gone.append(model_id)
        return True

    async def create(entry, config):
        return SimpleNamespace(has_active_requests=lambda: False)

    monkeypatch.setattr(manager, "_unload_model_locked", unload)
    monkeypatch.setattr(manager, "_create_and_load_engine", create)
    for name, bytes_ in (("chat", int(mac.ours * GIB)), ("new", new)):
        manager.register_model(
            name, "/x", estimated_bytes=bytes_, model_type=ModelType.LLM
        )
    chat = manager._entries["chat"]
    chat.is_loaded, chat.is_pinned = True, pinned
    chat.engine = SimpleNamespace(has_active_requests=lambda: False)
    chat.lease = ledger.reserve("model:chat", Kind.WEIGHTS, chat.estimated_bytes)
    asyncio.run(asyncio.wait_for(manager.get_engine("new"), 5))
    lost = new - max(mac.unclaimed, mac.available - mac.ours) * GIB
    worth = lost >= max(
        ma.COMPRESS_FREELY_BYTES, model_manager.UNLOAD_SHARE * mac.ours * GIB
    )
    assert new <= mac.available * GIB  # before: loaded at once, nothing unloaded
    # its first request needs room as well (H97: the model was read twice for it, or its first user was refused)
    room = new + model_manager.FIRST_REQUEST_BYTES <= mac.available * GIB
    assert gone == (["chat"] if (worth or not room) and not pinned else [])
    if size == 1.5:
        assert gone == []


def test_speech_and_chat_alternate_on_32_gb_without_a_reload():
    """1.5 GiB of speech beside an 18 GiB chat model that lacked 0.5: the chat model was loaded again per sentence."""
    mac = next(m for m in MACS if m.name.startswith("32 GB"))
    gate = _gate(mac)
    lost = gate.missing_without_ours(int(3.0 * GIB))
    assert 0 < lost < ma.COMPRESS_FREELY_BYTES
    chat = SimpleNamespace(estimated_bytes=18 * GIB)
    pick = ModelManager._least_loss
    assert pick([chat], lost, must=False) == []
    assert pick([chat], lost, must=True) == [chat]


@pytest.mark.parametrize(
    "missing,must,expected",
    [
        (4, True, ["b"]),  # the smallest that is enough, not the oldest
        (5, True, ["b"]),
        (6, True, ["b", "c"]),
        (11, True, ["a"]),
        (19, True, ["a", "b", "c"]),
        (20, True, []),  # all of them are not enough
        (4, False, ["b"]),
        (3, False, []),  # 3 of 5: cheaper to compress
        (7, False, ["b", "c"]),
        (8, False, []),  # 8 of 12
        (9, False, ["a"]),
    ],
)
def test_the_set_of_idle_models_with_the_smallest_loss(missing, must, expected):
    order = [
        SimpleNamespace(id=n, estimated_bytes=size * GIB)
        for n, size in (("a", 12), ("b", 5), ("c", 2))
    ]
    got = ModelManager._least_loss(order, missing * GIB, must=must)
    assert [e.id for e in got] == expected


def test_twelve_small_models_can_go_together():
    """Only the ten oldest were looked at: a request that needed eleven got none."""
    order = [SimpleNamespace(id=n, estimated_bytes=GIB) for n in range(12)]
    pick = ModelManager._least_loss
    assert [e.id for e in pick(order, 11 * GIB, must=True)] == list(range(11))
    assert pick(order, 13 * GIB, must=True) == []
    order.append(SimpleNamespace(id="big", estimated_bytes=30 * GIB))
    assert len(pick(order, 11 * GIB, must=True)) == 11  # not the big one
    assert [e.id for e in pick(order, 20 * GIB, must=True)] == ["big"]


def test_a_request_that_did_not_fit_before_is_held_then_refused_as_before():
    for mac in MACS:
        gate = _gate(mac)
        beyond = int((mac.available + 1) * GIB)
        held = gate.decide(beyond, 0, False)
        assert held.idle and not held.admit and not held.refuse
        end = gate.decide(beyond, 0, False, waited_s=ma.IDLE_WAIT_S)
        assert end.refuse and end.busy


def test_beside_running_work_the_reading_is_the_old_one():
    """16 GB, a prefill step of 3 s: our wired model was taken off a reading that did not contain it (P2a)."""
    mac = Mac("16 GB, busy", 16, 6, 2, 5.5, 0.3)
    assert _gate(mac).decide(int(0.3 * GIB), 0, True).admit
