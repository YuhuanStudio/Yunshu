"""Engagement counters: the module, the status field, and a guard that every path_matrix optimization named in SITES keeps its counter wiring (locked count() or cheap cell)."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from yunshu_engine import engagement

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "python" / "yunshu_engine"

# the optimizations that had no proof before the counters (yunshu-verify optmatrix --gaps), keyed as in path_matrix.json
SITES = [
    "cache_store_opt_out",
    "copy_rounds",
    "draft_family_coverage",
    "expert_stream",
    "guided_spec",
    "jump_forward",
    "kv_precision",
    "lora_adapters",
    "one_token_greedy",
    "penalties_in_spec",
    "prefill_kernels",
    "qwen4_fused_hc",
    "qwen4_gdn_fused",
    "qwen4_moe_prefill_fused",
    "sdpa_chunk_pre_nax",
    "spec_under_concurrency",
    "thinking_budget",
    "weight_quant_on_load",
    "wired_limit_generation",
]


def setup_function():
    engagement.reset()


def test_count_and_snapshot():
    engagement.count("a")
    engagement.count("a", 2)
    engagement.count("b")
    snap = engagement.snapshot()
    assert snap == {
        "a": {"count": 3, "last_ms": None},
        "b": {"count": 1, "last_ms": None},
    }


def test_timed_keeps_the_last_duration():
    with engagement.timed("t"):
        pass
    s = engagement.snapshot()["t"]
    assert s["count"] == 1 and s["last_ms"] is not None and s["last_ms"] >= 0


def test_counts_from_many_threads_are_exact():
    def work():
        for _ in range(1000):
            engagement.count("x")

    ts = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert engagement.snapshot()["x"]["count"] == 8000


def test_every_site_name_is_a_path_matrix_feature_and_has_a_counter_call():
    features = json.loads((ENGINE / "path_matrix.json").read_text())["features"]
    source = "\n".join(p.read_text() for p in ENGINE.rglob("*.py"))
    for name in SITES:
        assert name in features, f"{name} is not a path_matrix feature"
        # the wiring is the locked count() or engagement's cheap cell (a hot per-call site keeps
        # the same name and the same snapshot semantics -- see test_qwen4_host_tax.py)
        assert re.search(rf'engagement\.(?:count|cheap)\(\s*"{name}"', source), (
            f"no engagement.count/cheap({name!r}) call in yunshu_engine"
        )


def test_the_status_route_reports_the_counters(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tests.support.gateway_registry import registry
    from yunshu_gateway.routers.yunshu import router

    engagement.count("one_token_greedy")
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(router, prefix="/v1")
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    body = TestClient(app).get("/v1/yunshu/status").json()
    assert body["optimizations"]["one_token_greedy"]["count"] == 1
