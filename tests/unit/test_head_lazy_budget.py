"""The queued MTP-head prompt prefill is bounded by what its lazy graph really retains.

Every prompt span's head forward writes a new version of the head's KV buffers; the graph keeps all versions until it is
evaluated, so the retained bytes grow with the square of the prompt, not with the hidden states alone (2B, 104K-token
prompt: 15.2 GiB peak growth with the head queued, 3.7 GiB with it off; the hidden states are only 0.4 GiB of that).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_engine import engagement  # noqa: E402
from yunshu_engine.round_driver import driver  # noqa: E402

SPAN = 2048


def fake_driver():
    d = object.__new__(driver.RoundDriver)
    d.layer = SimpleNamespace(caps=SimpleNamespace(lazy_head=True))
    d._lazy_ids = {}
    d.lazy_heads = 0
    return d


def fake_row(kv_heads=2, head_dim=256):
    keys = SimpleNamespace(
        shape=(1, kv_heads, 131072, head_dim), dtype=SimpleNamespace(size=2)
    )
    return SimpleNamespace(
        head_lazy=0, mtp_cache=[SimpleNamespace(keys=keys, values=keys)]
    )


def first_eager_span(d, row, spans=80):
    hidden = SimpleNamespace(shape=(SPAN, 2048), dtype=SimpleNamespace(size=2))
    for k in range(1, spans + 1):
        item = SimpleNamespace(row=row, count=SPAN, start=(k - 1) * SPAN, end=k * SPAN)
        if not d._head_lazy(row, {id(row): row}, hidden, [item]):
            return k
    return None


def test_a_long_prompt_stops_queueing_the_head_when_its_graph_would_hold_the_budget():
    # hidden states alone: 8 MiB a span, 512 MiB only after 64 spans (131K tokens); the KV versions reach it at ~16 spans
    k = first_eager_span(fake_driver(), fake_row())
    assert k is not None and k <= 24, k


def test_a_short_prompt_still_queues_the_head():
    d = fake_driver()
    row = fake_row()
    hidden = SimpleNamespace(shape=(SPAN, 2048), dtype=SimpleNamespace(size=2))
    item = SimpleNamespace(row=row, count=SPAN, start=0, end=SPAN)
    before = engagement.snapshot().get("mtp_head_prefill_deferred", {}).get("count", 0)
    assert d._head_lazy(row, {id(row): row}, hidden, [item]) is True
    assert (
        engagement.snapshot().get("mtp_head_prefill_deferred", {}).get("count", 0)
        == before + 1
    )
