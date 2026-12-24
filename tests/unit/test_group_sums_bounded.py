"""The verify kernels' group-sum table must not pin every layer output (Metal resource limit)."""

import importlib
import threading
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("mod", ["omlx", "omlx_q4"])
def test_register_group_sums_is_bounded(mod):
    q = importlib.import_module(f"yunshu_engine.kernels.{mod}.verify_qmm")
    out = {}

    def run():
        xs = [object() for _ in range(q.GROUP_SUMS_MAX * 3)]
        for x in xs:
            q.register_group_sums(x, 1)
        out["n"] = len(q._ROUTE_ARMED.sums)
        out["last"] = q.group_sums_for(xs[-1])
        out["first"] = q.group_sums_for(xs[0])
        q.clear_group_sums()

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert out["n"] <= q.GROUP_SUMS_MAX
    assert out["last"] == 1 and out["first"] is None


def test_driver_step_clears_group_sums(monkeypatch):
    from yunshu_engine.round_driver import driver
    from yunshu_engine.round_driver.recovery import Recovery

    calls = []

    class Fake:
        rows: list = []
        layer = SimpleNamespace(clear_verify_state=lambda: calls.append(1))

        _emitted: list = []

        def _step_impl(self):
            raise RuntimeError("boom")

    fake = Fake()
    fake.recovery = Recovery(fake)

    with pytest.raises(RuntimeError):
        driver.RoundDriver.step(fake)
    assert calls == [1]
