"""SPEC-33: BatchRunner.close() severs the admission pins so an unload releases the model.

runner_build wires bound methods across objects: the MemoryGate holds this runner's
``held_decode_bytes`` and the APC manager's ``resident_bytes``, the manager holds the gate's
``apc_reserve_bytes`` as its reserve policy, and the runner holds the engine's budget recheck,
the round driver and the model. ``engine.stop()`` drops only the engine's own attributes, and
the SPEC-33 probe measured the resulting cycle surviving ``gc.collect()``: a root below the
Python object graph (invisible to referrer introspection) keeps one node alive, and the model
dangles off the runner. close() is the runner's unload hook, so it severs every pin itself;
these tests wire the same pins over fakes, hold one node from a "root" list that stands in for
that external root, and require the model's weakref to be dead after close() + gc.collect().

On main the first test fails: close() only unregisters ledger sources, so the root-reached
gate still reaches the runner and the model through the pin.
"""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable


class _FakeLedger:
    def remove_busy_source(self, token: object) -> None:
        pass

    def unregister_idle_releaser(self, owner: str) -> None:
        pass

    def unregister_source(self, owner: str) -> None:
        pass

    def unregister_committed_source(self, owner: str, fn: object) -> None:
        pass


class _FakeGate:
    """Stands in for MemoryGate: the two callables runner_build overwrites."""

    workspace = None

    def __init__(self) -> None:
        self.held_release: Callable[[], int] = lambda: 0
        self.apc_resident: Callable[[], int] = lambda: 0

    def apc_reserve_bytes(self, *args: object) -> int:
        return 0


class _FakeApc:
    """Stands in for YunshuAPCManager: the attribute runner_build overwrites."""

    reserve_policy: object = None

    def resident_bytes(self) -> int:
        return 0

    def shed_ram(self) -> int:
        return 0


class _FakeEngine:
    def _recheck_apc_budget(self) -> int:
        return 0


class _FakeModel:
    pass


def _wire(roots: list[object]) -> tuple:
    """A runner with the production pin wiring; the caller decides which node the root holds."""
    from yunshu_engine.batch_runner import BatchRunner

    eng = _FakeEngine()
    gate = _FakeGate()
    apc = _FakeApc()
    model = _FakeModel()
    runner = object.__new__(BatchRunner)  # no __init__: the fakes are the whole world
    runner.ledger = _FakeLedger()
    runner._busy_token = "token"
    runner._idle_owner = "llm-runner:test"
    runner._ledger_owners = []
    runner.memory_gate = gate
    runner.apc_manager = apc
    runner.driver = object()
    runner._background_driver = None
    runner._vocab_owner = None
    runner._driver_jobs = {}
    runner.drafter = object()
    runner.head_drafter = None
    runner.model = model
    runner._apc_budget_recheck = eng._recheck_apc_budget
    # the wiring exactly as runner_build does it
    gate.held_release = runner.held_decode_bytes
    gate.apc_resident = apc.resident_bytes
    apc.reserve_policy = gate.apc_reserve_bytes
    return model, gate, apc, eng, runner


def _release_and_check(rooted: str) -> None:
    roots: list[object] = []
    model, gate, apc, eng, runner = _wire(roots)
    w_model, w_gate, w_runner, w_apc, w_eng = (
        weakref.ref(model),
        weakref.ref(gate),
        weakref.ref(runner),
        weakref.ref(apc),
        weakref.ref(eng),
    )
    # the root below the Python object graph keeps exactly one node alive; the other nodes of
    # the cycle are unreachable once close() severs the pins and the locals go away
    if rooted == "gate":
        roots.append(gate)
    elif rooted == "runner":
        roots.append(runner)
    else:
        roots.append(apc)
    runner.close()
    del runner, gate, apc, model, eng
    gc.collect()
    # the model and the engine are never rooted: they die in every case
    assert w_model() is None, (
        f"a root holding the {rooted} kept the model alive past close()"
    )
    assert w_eng() is None, (
        f"a root holding the {rooted} kept the engine alive past close()"
    )
    # the rooted node survives (that is what a root does) but must be inert, and everything
    # else in the cycle must be unreachable
    if rooted == "gate":
        assert w_runner() is None
        gate = w_gate()
        assert gate is not None
        assert gate.held_release() == 0
        assert gate.apc_resident() == 0
    elif rooted == "runner":
        runner = w_runner()
        assert runner is not None  # the rooted husk survives, stripped of the model
        assert runner.model is None
        assert runner.memory_gate is None
        assert w_gate() is None
        assert w_apc() is None
    else:  # the manager
        assert w_runner() is None
        assert w_gate() is None
        apc = w_apc()
        assert apc is not None
        assert apc.reserve_policy is None
    roots.clear()


def test_close_releases_the_model_when_a_root_holds_the_gate() -> None:
    _release_and_check("gate")


def test_close_releases_the_model_when_a_root_holds_the_runner() -> None:
    _release_and_check("runner")


def test_close_releases_the_model_when_a_root_holds_the_apc_manager() -> None:
    _release_and_check("apc")
