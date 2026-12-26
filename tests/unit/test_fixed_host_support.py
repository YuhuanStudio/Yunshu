"""The fixed-host fixture wins over the machine's own memory state (SPEC-112).

``tests/support/fixed_host.py`` gives a test a host of 64 GB with plenty free and normal pressure. This proves it on
the CPU: with the real reading patched underneath to "critical, 1 GB free", an admission built under the fixture still
reports the fixed host and asks for nothing back, while one built outside it sees the critical host and does.
"""

from __future__ import annotations

from tests.support.fixed_host import fixed_host
from yunshu_engine import memory_admission as ma
from yunshu_engine.memory_admission import GIB, LEVEL_CRITICAL

CONFIG = {
    "text_config": {
        "num_hidden_layers": 8,
        "layer_types": ["full_attention"] * 8,
        "num_key_value_heads": 4,
        "num_attention_heads": 8,
        "head_dim": 128,
        "hidden_size": 2048,
    }
}


def _critical() -> ma.HostMemory:
    """The machine this test would fail on: the kernel at critical pressure, 1 GB free, swap grown."""
    return ma.HostMemory(64 * GIB, 1 * GIB, 4 * GIB, LEVEL_CRITICAL)


def _gate(reserve_gib: float = 6.0, read=None) -> ma.MemoryGate:
    return ma.MemoryGate(
        kv_per_token=ma.kv_bytes_per_token(CONFIG),
        act_per_token=ma.activation_bytes_per_token(CONFIG),
        reserve_bytes=int(reserve_gib * GIB),
        attn_heads=8,
        ttl_s=0.0,
        **({"read": read} if read is not None else {}),
    )


def _critical_host(monkeypatch) -> None:
    """The same reading, at the module the default comes from. It cannot reach an admission already built (the
    default ``read=read_host`` is bound at def time), which is why the tests below hand it to the constructor."""
    monkeypatch.setattr(ma, "read_host", _critical)


def test_a_gate_built_under_the_fixture_ignores_a_critical_host(monkeypatch):
    _critical_host(monkeypatch)
    with fixed_host(monkeypatch):
        gate = _gate(
            read=_critical
        )  # the reader the machine would give, overridden by the fixture
        host = gate.host()
        assert host is not None and host.level == ma.LEVEL_NORMAL
        assert host.room(squeeze=True) == 48 * GIB
        assert gate.pressure_shortfall() == 0
        assert gate.snapshot()["pressure_level"] == ma.LEVEL_NORMAL


def test_the_same_reader_outside_the_fixture_sees_the_critical_host(monkeypatch):
    _critical_host(monkeypatch)
    gate = _gate(read=_critical)
    host = gate.host()
    assert host is not None and host.level == LEVEL_CRITICAL
    assert gate.pressure_shortfall() > 0


def test_the_ledger_admission_is_fixed_too(monkeypatch):
    from yunshu_engine.memory_ledger import get_ledger, reset_ledger

    _critical_host(monkeypatch)
    reset_ledger()
    try:
        with fixed_host(monkeypatch):
            admission = get_ledger().admission()
            host = admission.host()
            assert host is not None and host.level == ma.LEVEL_NORMAL
            assert admission.pressure_shortfall() == 0
        # and the ledger the fixture does not cover: its own reader is the machine's
        reset_ledger()
        plain = get_ledger().admission()
        assert (
            plain.host() is not None
        )  # readable: this test does not claim what the machine says
    finally:
        reset_ledger()


def test_the_physical_total_is_the_fixture_s(monkeypatch):
    with fixed_host(monkeypatch, total_gib=32):
        assert ma.effective_total_bytes(ma.total_memory_bytes(), None) == 32 * GIB
