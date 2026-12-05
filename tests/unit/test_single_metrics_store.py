"""One metrics store: the token counters a router records reach /metrics exactly once and tracing keeps no second store."""

from __future__ import annotations

import re
import threading

import pytest

pytest.importorskip("fastapi")


def _tokens_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if re.match(r"yunshu_tokens_total\{", ln)]


@pytest.mark.parametrize("router", ["chat", "completions"])
def test_router_token_counters_reach_metrics_once(router, monkeypatch) -> None:
    import importlib

    from yunshu_gateway.middleware import metrics as mw

    mod = importlib.import_module(f"yunshu_gateway.routers.{router}")
    # a private store: the process-wide singleton is also written by any request another test left running on this xdist worker
    # (worksteal puts such tests next to this one), which moved the counters between the snapshot and the assertion
    # and only this thread sees it: a request another test left running on a background thread keeps writing to the real singleton
    store, real, me = mw._Metrics(), mw.get_metrics, threading.get_ident()
    monkeypatch.setattr(
        mw, "get_metrics", lambda: store if threading.get_ident() == me else real()
    )
    m = mw.get_metrics()
    before = (m.prompt_tokens, m.completion_tokens)
    mod._record_metrics(10, 5)
    assert (m.prompt_tokens, m.completion_tokens) == (before[0] + 10, before[1] + 5)
    lines = _tokens_lines(m.to_prometheus())
    assert len(lines) == 2
    assert set(lines) == {
        f'yunshu_tokens_total{{type="prompt"}} {before[0] + 10}',
        f'yunshu_tokens_total{{type="completion"}} {before[1] + 5}',
    }


def test_tracing_holds_no_second_metrics_store() -> None:
    from yunshu_engine import tracing

    assert not hasattr(tracing, "MetricsAggregatorV2")
    assert not hasattr(tracing, "get_metrics_v2")
