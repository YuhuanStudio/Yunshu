"""The console's read-only QA routes: unconfigured, empty and populated stores, filters, 404s, permission and no writes."""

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


@pytest.fixture
def client():
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(admin_qa.router, prefix="/v1")
    return TestClient(app)


@pytest.fixture
def store(tmp_path, monkeypatch):
    vsession.qa_fixture(tmp_path)
    monkeypatch.setenv("YUNSHU_VERIFY_RESULTS", str(tmp_path))
    return tmp_path


PATHS = [
    "/runs",
    "/runs/fixture-new",
    "/runs/fixture-new/cells",
    "/runs/fixture-new/sessions",
    "/coverage",
]


@pytest.mark.parametrize("path", PATHS)
def test_unconfigured_store_is_404_with_the_setting_named(client, monkeypatch, path):
    monkeypatch.delenv("YUNSHU_VERIFY_RESULTS", raising=False)
    r = client.get("/v1/yunshu/qa" + path)
    assert r.status_code == 404 and "YUNSHU_VERIFY_RESULTS" in str(r.json())


def test_configured_but_empty_directory_says_no_results(client, tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_VERIFY_RESULTS", str(tmp_path))
    r = client.get("/v1/yunshu/qa/runs")
    assert r.status_code == 404 and "no verification results yet" in str(r.json())


def test_runs_newest_first_with_cell_counts_and_filters(client, store):
    data = client.get("/v1/yunshu/qa/runs").json()["data"]
    assert [r["run_id"] for r in data] == ["fixture-new", "fixture-old"]
    assert data[0]["cells"] == {"FAIL": 1, "PASS": 1}
    assert (
        len(client.get("/v1/yunshu/qa/runs", params={"limit": 1}).json()["data"]) == 1
    )
    assert (
        client.get("/v1/yunshu/qa/runs", params={"tier": "nightly"}).json()["data"]
        == []
    )
    assert (
        len(client.get("/v1/yunshu/qa/runs", params={"commit": "abc"}).json()["data"])
        == 2
    )
    assert (
        client.get("/v1/yunshu/qa/runs", params={"commit": "zzz"}).json()["data"] == []
    )


def test_run_detail_cells_and_sessions(client, store):
    run = client.get("/v1/yunshu/qa/runs/fixture-new").json()
    assert run["verdict"] == "FAIL" and run["sessions"][0]["load_s"] == 1.5
    cells = client.get(
        "/v1/yunshu/qa/runs/fixture-new/cells", params={"status": "FAIL"}
    ).json()["data"]
    assert [c["cell_id"] for c in cells] == ["bad"] and cells[0]["reasons"] == [
        "fixture reason"
    ]
    assert (
        client.get("/v1/yunshu/qa/runs/fixture-new/sessions").json()["data"][0]["model"]
        == "m"
    )
    for sub in ("", "/cells", "/sessions"):
        assert client.get(f"/v1/yunshu/qa/runs/nope{sub}").status_code == 404


def test_coverage_takes_the_latest_known_status_per_item(client, store):
    cov = client.get("/v1/yunshu/qa/coverage").json()
    assert cov["by_kind"] == {"route": {"FAIL": 1}} and cov["runs_considered"] == 2
    # a newer run that did not execute the item (NOT_RUN) must not hide the last real result
    db = sqlite3.connect(store / "index.sqlite")
    db.execute("INSERT INTO runs (run_id, started) VALUES ('later', 9.0)")
    db.execute("INSERT INTO coverage VALUES ('later', 'route:GET /x', 'NOT_RUN', '[]')")
    db.commit()
    assert client.get("/v1/yunshu/qa/coverage").json()["by_kind"] == {
        "route": {"FAIL": 1}
    }


def test_the_routes_never_write(client, store):
    before = (
        sqlite3.connect(store / "index.sqlite")
        .execute("SELECT COUNT(*) FROM runs")
        .fetchone()
    )
    for path in PATHS:
        client.get("/v1/yunshu/qa" + path)
    assert (
        sqlite3.connect(store / "index.sqlite")
        .execute("SELECT COUNT(*) FROM runs")
        .fetchone()
        == before
    )
    assert all(m == "GET" for r in admin_qa.router.routes for m in r.methods)
    with pytest.raises(sqlite3.OperationalError):
        admin_qa._db().execute(
            "DELETE FROM runs"
        )  # query_only: a write is an error even if code tried


def test_admin_permission_is_required(client, store, monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "false")
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "secret")
    assert client.get("/v1/yunshu/qa/runs").status_code in (401, 403)
    assert (
        client.get(
            "/v1/yunshu/qa/runs", headers={"Authorization": "Bearer secret"}
        ).status_code
        == 200
    )


def test_trends_series_are_oldest_first_per_cell_metric_model(client, store):
    data = client.get("/v1/yunshu/qa/trends").json()["data"]
    assert [(s["cell_id"], s["metric"], s["model"]) for s in data] == [
        ("ok", "decode_tps", "m")
    ]
    assert [p["value"] for p in data[0]["points"]] == [10.0, 12.5]
    assert data[0]["points"][-1]["commit"] == "abc123def"
    assert (
        client.get("/v1/yunshu/qa/trends", params={"model": "other"}).json()["data"]
        == []
    )
    assert (
        len(
            client.get("/v1/yunshu/qa/trends", params={"limit": 2}).json()["data"][0][
                "points"
            ]
        )
        == 2
    )
