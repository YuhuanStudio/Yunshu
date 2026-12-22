"""An eval and its runs belong to who created them: the runs hold samples of that caller's stored conversations."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.api_keys_support import H
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers import evals
from yunshu_gateway.security import key_store

EVAL = {
    "name": "e",
    "data_source_config": {"type": "custom", "item_schema": {"type": "object"}},
    "testing_criteria": [
        {
            "type": "string_check",
            "name": "g",
            "input": "{{item.a}}",
            "reference": "x",
            "operation": "eq",
        }
    ],
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    monkeypatch.setenv("YUNSHU_EVALS_DIR", str(tmp_path / "evals"))
    store = key_store.configure(tmp_path / "keys.json")
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(evals.router, prefix="/v1")
    with TestClient(app) as c:
        c.keys = {
            n: H(store.create(n, ["admin" if n == "root" else "infer"])[1])
            for n in ("a", "b", "root")
        }
        yield c
    key_store._store = None


def test_another_keys_eval_is_not_there(client):
    a, b, root = (client.keys[n] for n in ("a", "b", "root"))
    made = client.post("/v1/evals", json=EVAL, headers=a)
    assert made.status_code == 200, made.text
    eid = made.json()["id"]
    assert "_owner" not in made.json()
    assert client.get("/v1/evals", headers=b).json()["data"] == []
    for method, path, body in (
        ("GET", "", None),
        ("POST", "", {"name": "mine now"}),
        ("DELETE", "", None),
        ("GET", "/runs", None),
        ("POST", "/runs", {"data_source": {"type": "jsonl", "source": {}}}),
    ):
        r = client.request(method, f"/v1/evals/{eid}{path}", json=body, headers=b)
        assert r.status_code == 404, (method, path, r.status_code)
    assert client.get(f"/v1/evals/{eid}", headers=root).json()["name"] == "e"
    assert client.delete(f"/v1/evals/{eid}", headers=a).status_code == 200
