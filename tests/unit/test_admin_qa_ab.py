"""The console's read-only A/B, trend and coverage-trend QA routes, checked against a throwaway result store.

Each route has a negative control: an unknown run is 404, an A/B route on a non-A/B run is 404, a malformed query is 422.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_gateway.routers import admin_qa  # noqa: E402
from yunshu_verify import session as vsession  # noqa: E402
from yunshu_verify.store import ResultStore  # noqa: E402

AB = "ab-fixture"


@pytest.fixture
def client():
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(admin_qa.router, prefix="/v1")
    return TestClient(app)


def _ab_run(st: ResultStore) -> None:
    """An A/B run: base and candidate, one stage that failed (with a reason), arm cells for two rounds, budget metrics."""
    st.append(
        AB,
        {
            "t": "run",
            "run_id": AB,
            "tier": "ab",
            "device": "m5",
            "started": 3.0,
            "ended": 4.0,
            "verdict": "FAIL",
            "commit_sha": "candsha",
            "branch": "ab:lbl",
            "gpu_s": 120.0,
            "dirty": 0,
            "base_sha": "basesha",
            "label": "lbl",
            "suite": "quick",
        },
    )
    st.append(
        AB,
        {
            "t": "session",
            "session_id": f"{AB}/base",
            "run_id": AB,
            "model": "m",
            "loads": 1,
            "status": "done",
        },
    )
    for rnd in (1, 2):
        for arm, status in (("base", "PASS"), ("cand", "FAIL")):
            st.append(
                AB,
                {
                    "t": "cell",
                    "run_id": AB,
                    "cell_id": "speed_decode",
                    "session_id": f"{AB}/base",
                    "model": "m",
                    "variant": f"{arm}.r{rnd}",
                    "status": status,
                    "wall_s": 1.0 + rnd,
                    "reasons": [] if status == "PASS" else ["slower"],
                },
            )
    st.append(
        AB,
        {
            "t": "cell",
            "run_id": AB,
            "cell_id": "ab:speed",
            "session_id": f"{AB}/ab",
            "model": "m",
            "variant": "base-vs-cand",
            "status": "FAIL",
            "wall_s": 0.0,
            "probes_json": {"n": 3},
            "reasons": ["decode_tps regressed 4.0%"],
        },
    )
    st.append(
        AB,
        {
            "t": "cell",
            "run_id": AB,
            "cell_id": "ab:identity",
            "session_id": f"{AB}/ab",
            "model": "m",
            "variant": "base-vs-cand",
            "status": "PASS",
            "wall_s": 0.0,
        },
    )
    for name, value, ctx in (
        ("decode_tps.delta_pct", -4.0, None),
        ("decode_tps.noise_pct", 1.0, None),
        ("prefill_tps.delta_pct", 2.5, 32768),
        ("prefill_tps.noise_pct", 0.5, 32768),
    ):
        st.append(
            AB,
            {
                "t": "metric",
                "run_id": AB,
                "cell_id": "ab:speed",
                "name": name,
                "value": value,
                "unit": "%",
                "n": 3,
                "noise": 1.0,
                "ctx": ctx,
                "kind": "ab",
            },
        )
    st.append(
        AB,
        {
            "t": "metric",
            "run_id": AB,
            "cell_id": "ab:budget",
            "name": "gpu_s",
            "value": 120.0,
            "unit": "s",
            "kind": "budget",
        },
    )
    st.append(
        AB,
        {
            "t": "metric",
            "run_id": AB,
            "cell_id": "ab:budget",
            "name": "loads",
            "value": 4,
            "unit": "n",
            "kind": "budget",
        },
    )
    st.append(
        AB,
        {
            "t": "coverage",
            "run_id": AB,
            "item_id": "route:GET /x",
            "status": "FAIL",
            "cell_ids": ["speed_decode"],
        },
    )


@pytest.fixture
def store(tmp_path, monkeypatch):
    vsession.qa_fixture(
        tmp_path
    )  # fixture-old (PASS, started 1.0) and fixture-new (FAIL, started 2.0), both tier merge
    st = ResultStore(tmp_path)
    _ab_run(st)
    st.close()
    monkeypatch.setenv("YUNSHU_VERIFY_RESULTS", str(tmp_path))
    return tmp_path


def test_ab_run_joins_base_candidate_comparison_and_arms(client, store):
    r = client.get(f"/v1/yunshu/qa/ab/{AB}")
    assert r.status_code == 200
    body = r.json()
    assert (
        body["object"] == "yunshu.qa.ab"
        and body["verdict"] == "FAIL"
        and body["gpu_s"] == 120.0
    )
    assert body["candidate"] == {"commit": "candsha", "branch": "ab:lbl"}
    assert (
        body["base"] == {"commit": "basesha"}
        and body["label"] == "lbl"
        and body["suite"] == "quick"
    )
    assert body["loads"] == 4
    stages = {c["stage"]: c for c in body["comparison"]}
    assert set(stages) == {"speed", "identity"}
    assert stages["speed"]["status"] == "FAIL"
    assert stages["speed"]["reasons"] == ["decode_tps regressed 4.0%"]
    rows = {(row["metric"], row["ctx"]): row for row in stages["speed"]["rows"]}
    assert (
        rows[("decode_tps", None)]["delta_pct"] == -4.0
        and rows[("decode_tps", None)]["noise_pct"] == 1.0
    )
    assert (
        rows[("prefill_tps", 32768)]["delta_pct"] == 2.5
        and rows[("prefill_tps", 32768)]["n"] == 3
    )
    arms = sorted((a["arm"], a["round"], a["status"]) for a in body["arms"])
    assert arms == [
        ("base", 1, "PASS"),
        ("base", 2, "PASS"),
        ("cand", 1, "FAIL"),
        ("cand", 2, "FAIL"),
    ]
    assert {a["cell_id"] for a in body["arms"]} == {"speed_decode"}
    assert all(a["reasons"] == ["slower"] for a in body["arms"] if a["arm"] == "cand")


def test_ab_run_without_event_file_keeps_base_unknown(client, store):
    (store / "runs" / AB / "events.jsonl").unlink()
    body = client.get(f"/v1/yunshu/qa/ab/{AB}").json()
    assert body["base"] == {"commit": None} and body["label"] is None
    assert len(body["comparison"]) == 2


def test_negative_controls_unknown_run_and_non_ab_run_are_404(client, store):
    r = client.get("/v1/yunshu/qa/ab/no-such-run")
    assert r.status_code == 404 and "no-such-run" in str(r.json())
    r = client.get("/v1/yunshu/qa/ab/fixture-new")
    assert r.status_code == 404 and r.json()["detail"]["code"] == "qa_not_ab_run"


def test_trend_points_are_oldest_first_with_commit_time_value_noise(client, store):
    body = client.get(
        "/v1/yunshu/qa/trend",
        params={"cell": "ok", "metric": "decode_tps", "model": "m"},
    ).json()
    assert body["object"] == "yunshu.qa.trend" and body["unit"] == "tok/s"
    assert [p["value"] for p in body["points"]] == [10.0, 12.5]
    assert [p["commit"] for p in body["points"]] == ["abc123def", "abc123def"]
    assert [p["time"] for p in body["points"]] == [1.0, 2.0]
    assert all(
        p["samples"] == 1 and p["noise"] is None and p["ctx"] is None
        for p in body["points"]
    )
    assert body["contexts"] == []


def test_trend_limit_model_and_ctx_filters_and_unknown_series(client, store):
    assert (
        len(
            client.get(
                "/v1/yunshu/qa/trend",
                params={"cell": "ok", "metric": "decode_tps", "limit": 2},
            ).json()["points"]
        )
        == 2
    )
    assert (
        client.get(
            "/v1/yunshu/qa/trend",
            params={"cell": "ok", "metric": "decode_tps", "model": "other"},
        ).json()["points"]
        == []
    )
    ctx = client.get(
        "/v1/yunshu/qa/trend",
        params={"cell": "ab:speed", "metric": "prefill_tps.delta_pct", "ctx": 32768},
    ).json()
    assert [p["value"] for p in ctx["points"]] == [2.5] and ctx["points"][0][
        "ctx"
    ] == 32768
    assert (
        client.get(
            "/v1/yunshu/qa/trend",
            params={"cell": "ab:speed", "metric": "prefill_tps.delta_pct", "ctx": 1},
        ).json()["points"]
        == []
    )
    unknown = client.get(
        "/v1/yunshu/qa/trend", params={"cell": "nope", "metric": "nope"}
    )
    assert (
        unknown.status_code == 200
        and unknown.json()["points"] == []
        and unknown.json()["unit"] is None
    )


def test_trend_averages_repeated_samples_of_one_run(client, tmp_path, monkeypatch):
    vsession.qa_fixture(tmp_path)
    st = ResultStore(tmp_path)
    for v in (1.0, 3.0):
        st.append(
            "fixture-new",
            {
                "t": "metric",
                "run_id": "fixture-new",
                "cell_id": "ok",
                "name": "lat",
                "value": v,
                "unit": "s",
                "noise": 0.1,
            },
        )
    st.close()
    monkeypatch.setenv("YUNSHU_VERIFY_RESULTS", str(tmp_path))
    point = client.get(
        "/v1/yunshu/qa/trend", params={"cell": "ok", "metric": "lat"}
    ).json()["points"][0]
    assert point["value"] == 2.0 and point["samples"] == 2 and point["noise"] == 0.1
    assert point["ctx"] is None


def test_coverage_trend_counts_by_status_per_run_oldest_first(client, store):
    data = client.get("/v1/yunshu/qa/coverage/trend").json()["data"]
    assert [d["run_id"] for d in data] == ["fixture-old", "fixture-new", AB]
    assert data[1]["counts"] == {"FAIL": 1}
    assert data[2]["counts"] == {"FAIL": 1} and data[2]["items"] == 1
    assert data[0]["counts"] == {"PASS": 1}
    assert (
        len(
            client.get("/v1/yunshu/qa/coverage/trend", params={"runs": 2}).json()[
                "data"
            ]
        )
        == 2
    )


def test_malformed_queries_are_422(client, store):
    assert (
        client.get("/v1/yunshu/qa/trend").status_code == 422
    )  # cell and metric are required
    assert client.get("/v1/yunshu/qa/trend", params={"cell": "ok"}).status_code == 422
    assert (
        client.get(
            "/v1/yunshu/qa/trend", params={"cell": "", "metric": "x"}
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/v1/yunshu/qa/trend", params={"cell": "ok", "metric": "x", "limit": 1}
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/v1/yunshu/qa/trend", params={"cell": "ok", "metric": "x", "ctx": "big"}
        ).status_code
        == 422
    )
    assert (
        client.get("/v1/yunshu/qa/coverage/trend", params={"runs": 0}).status_code
        == 422
    )


def test_new_routes_never_write_and_need_admin(client, store, monkeypatch):
    before = (
        sqlite3.connect(store / "index.sqlite")
        .execute("SELECT COUNT(*) FROM metrics")
        .fetchone()
    )
    for path in (
        f"/ab/{AB}",
        "/trend?cell=ok&metric=decode_tps",
        "/coverage/trend",
    ):
        client.get("/v1/yunshu/qa" + path)
    assert (
        sqlite3.connect(store / "index.sqlite")
        .execute("SELECT COUNT(*) FROM metrics")
        .fetchone()
        == before
    )
    new = [
        r
        for r in admin_qa.router.routes
        if r.path
        in ("/yunshu/qa/ab/{run_id}", "/yunshu/qa/trend", "/yunshu/qa/coverage/trend")
    ]
    assert len(new) == 3 and all(m == "GET" for r in new for m in r.methods)
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "false")
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "secret")
    assert client.get(f"/v1/yunshu/qa/ab/{AB}").status_code in (401, 403)
    assert client.get(
        "/v1/yunshu/qa/trend", params={"cell": "ok", "metric": "x"}
    ).status_code in (401, 403)
