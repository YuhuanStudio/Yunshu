"""A memory state of the test's own (SPEC-112): 64 GB total, plenty free, pressure normal.

Two things ask the real host how much room there is. The runner's gate (``memory_admission.MemoryGate``, built by
``build_gate``) and the process ledger's admission (``MemoryLedger.admission``) both read through
``HostAdmission._read``, whose default is ``memory_admission.read_host`` — available bytes, the kernel pressure level
and swap (``memory_admission.py:270``). Everything the product does with a short host goes through that one reading:
the headroom arithmetic that holds a request ("needs 2.94 GiB, headroom 6.16 GiB (keeping 4.0 GiB free)",
``batch_runner.py:2965``), the critical-pressure refusal (``memory_admission.py:777``) and the idle shed of APC RAM
entries (``batch_runner._idle_pressure_check`` -> ``_shed_under_pressure``). On a laptop where the user's own programs
hold the memory those tests of the reply cache and of the per-turn memory fail, and pass elsewhere.

The default is bound at def time (``read: Callable = read_host``), so patching ``memory_admission.read_host`` does not
reach an object already built; this replaces ``HostAdmission.__init__`` instead, which every admission of the process
goes through whenever it is built.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

from yunshu_engine import apc_manager, memory_ledger
from yunshu_engine.memory_admission import (
    GIB,
    LEVEL_NORMAL,
    HostAdmission,
    HostMemory,
)


def reading(
    total_gib: int = 64, free_gib: int = 48, level: int = LEVEL_NORMAL
) -> HostMemory:
    """One reading of a host with ``free_gib`` of its ``total_gib`` free and the kernel's pressure at ``level``."""
    return HostMemory(total_gib * GIB, free_gib * GIB, 0, level)


@contextlib.contextmanager
def fixed_host(
    monkeypatch,
    total_gib: int = 64,
    free_gib: int = 48,
    level: int = LEVEL_NORMAL,
) -> Iterator[HostMemory]:
    """Every admission built inside this block reads ``reading()`` instead of the machine, the ledger included, and
    the physical total both the reserve default and the APC RAM budget derive from is ``total_gib``."""
    host = reading(total_gib, free_gib, level)

    def read() -> HostMemory:
        return host

    admission_init = HostAdmission.__init__

    def admission_init_fixed(self, *args, **kwargs):
        kwargs["read"] = read
        admission_init(self, *args, **kwargs)

    monkeypatch.setattr(HostAdmission, "__init__", admission_init_fixed)

    ledger_init = memory_ledger.MemoryLedger.__init__

    def ledger_init_fixed(self, *args, **kwargs):
        kwargs["read"] = read
        ledger_init(self, *args, **kwargs)

    monkeypatch.setattr(memory_ledger.MemoryLedger, "__init__", ledger_init_fixed)
    existing = memory_ledger.__dict__.get("_ledger")
    if existing is not None:  # a ledger an autouse fixture already made
        monkeypatch.setattr(existing, "_read", read)

    from yunshu_engine import memory_admission

    monkeypatch.setattr(memory_admission, "total_memory_bytes", lambda: total_gib * GIB)
    monkeypatch.setattr(apc_manager, "total_memory_bytes", lambda: total_gib * GIB)
    # the prefix cache asks the machine itself before a restore (12-27: "restore was skipped for memory (headroom
    # 1.4 GiB)" on the laptop, and a reply that was stored counted as lost)
    monkeypatch.setattr(
        apc_manager.APCManager, "_memory_headroom", lambda self: free_gib * GIB
    )
    yield host
