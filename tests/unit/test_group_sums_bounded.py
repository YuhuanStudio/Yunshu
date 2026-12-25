"""The verify kernels' group-sum table must not pin every layer output (Metal resource limit)."""

import importlib
import threading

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
    """Also a step that fails: the real driver of a tiny model."""
    from tests.support import round_driver_dense_support as dense

    driver = dense.make(dense.tiny_dense(), dense_layer=False)
    calls = []
    monkeypatch.setattr(
        type(driver.layer), "clear_verify_state", lambda self: calls.append(1)
    )

    def boom():
        raise ValueError("boom")

    monkeypatch.setattr(driver, "_step_impl", boom)
    with pytest.raises(ValueError, match="boom"):
        driver.step()
    assert calls == [1]
