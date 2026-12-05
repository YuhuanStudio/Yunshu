"""Non-text rates divide by the time a request's closures ran on the MLX thread, not its wall time."""

import time
from concurrent.futures import ThreadPoolExecutor

from yunshu_engine import engine_clock
from yunshu_gateway import modality_metrics


# the shape of mlx_executor._TimedExecutor (which imports mlx)
class _Pool(ThreadPoolExecutor):
    def submit(self, fn, /, *a, **k):
        return super().submit(engine_clock.timed(fn), *a, **k)


def test_closure_time_goes_to_the_sink_only_inside_a_tracked_request():
    pool = _Pool(max_workers=1)
    seen: list[float] = []
    pool.submit(time.sleep, 0.01).result()
    assert seen == []
    tok = engine_clock.busy_sink.set(seen.append)
    try:
        pool.submit(time.sleep, 0.05).result()
    finally:
        engine_clock.busy_sink.reset(tok)
    assert len(seen) == 1 and 0.04 < seen[0] < 0.3


def test_rate_uses_engine_time_and_says_so():
    # 10 items, 5 s of request wall time (queued behind other models), 0.5 s of real work
    row = {
        "t": time.time(),
        "modality": "embedding",
        "duration_s": 5.0,
        "engine_s": 0.5,
        "items": 10,
    }
    modality_metrics.ledger.clear()
    modality_metrics.observe({**row, "model": "emb"})
    act = modality_metrics.activity("emb", "embedding")
    assert act["rates"]["items_per_s"] == 20.0 and act["rates_basis"] == "engine"
    modality_metrics.ledger.clear()
    modality_metrics.observe({**row, "engine_s": None, "model": "emb"})
    act = modality_metrics.activity("emb", "embedding")
    assert (
        act["rates"]["items_per_s"] == 2.0 and act["rates_basis"] == "request_wall_time"
    )
    modality_metrics.ledger.clear()


def test_call_accumulates_engine_seconds_from_several_closures():
    call = modality_metrics.Call("r", "image", "/v1/images/generations")
    call.add_engine_s(0.25)
    call.add_engine_s(0.5)
    entry = modality_metrics.finished_entry(call, 200, "img")
    assert entry["engine_s"] == 0.75
