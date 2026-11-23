"""op_parity (P-025): the pure comparison, the executor with fake ops (incl. its negative control), and the spec's cells."""

import numpy as np

from yunshu_verify import opparity
from yunshu_verify.executors import Ctx, Fail, executor
from yunshu_verify.spec import Cell


def _cell(op: str) -> Cell:
    return Cell(
        id=f"op_parity_{op}",
        covers=(f"kernel:{op}",),
        level="L1",
        kind="op_parity",
        params={"op": op},
    )


def test_nmse_zero_for_identical_and_inf_for_nan_or_shape_mismatch():
    a = np.arange(6, dtype=np.float32)
    assert opparity.nmse(a, a) == 0.0
    assert opparity.nmse(a, np.append(a, 1.0)) == float("inf")
    assert opparity.nmse(a, a * np.nan) == float("inf")
    assert 0.0 < opparity.nmse(a, a + 1e-3) < 1e-5


def test_compare_bit_bound_rejects_one_ulp_while_nmse_bound_accepts_it():
    a = np.ones(8, dtype=np.float32)
    b = a.copy()
    b[0] = np.nextafter(b[0], 2)
    assert opparity.compare(opparity.Case("x", a, b, bit=True))["ok"] is False
    assert opparity.compare(opparity.Case("x", a, b, max_nmse=1e-6))["ok"] is True


def test_executor_fails_on_a_wrong_kernel_and_passes_a_right_one(monkeypatch):
    ref = np.linspace(0, 1, 16, dtype=np.float32)
    monkeypatch.setitem(
        opparity.OPS, "good", lambda: [opparity.Case("c", ref, ref.copy(), bit=True)]
    )
    monkeypatch.setitem(
        opparity.OPS, "bad", lambda: [opparity.Case("c", ref, ref * 1.5, max_nmse=1e-3)]
    )
    run = executor("op_parity")
    assert run(_cell("good"), Ctx()).status == "PASS"
    try:
        run(_cell("bad"), Ctx())
        status, why = "PASS", ""
    except Fail as exc:
        status, why = "FAIL", str(exc)
    assert status == "FAIL" and "c: nmse" in why


def test_executor_is_not_applicable_when_the_device_cannot_run_the_kernel(monkeypatch):
    def op():
        raise opparity.Unsupported("needs M5")

    monkeypatch.setitem(opparity.OPS, "dev", op)
    out = executor("op_parity")(_cell("dev"), Ctx())
    assert out.status == "N/A" and "needs M5" in out.reasons[0]


def test_spec_cells_name_registered_ops_and_cover_their_kernel():
    from yunshu_verify import spec

    cells = [c for c in spec.load_cells() if c.kind == "op_parity"]
    assert {c.params["op"] for c in cells} == set(opparity.OPS)
    for c in cells:
        assert c.covers == (f"kernel:{c.params['op']}",), c.id
