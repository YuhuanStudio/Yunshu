"""Every engine and console route has a recorded access decision (``scripts/dev/caller_gates.json``)."""

import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "dev"))

import caller_table as ct  # noqa: E402


def test_no_route_is_without_a_decision():
    pytest.importorskip("mlx.core")  # the engine app imports the engine
    recorded = json.loads(ct.DECISIONS.read_text())
    now = ct.routes()
    changed = {
        k: (recorded.get(k, "new route"), now.get(k, "removed"))
        for k in {*recorded, *now}
        if recorded.get(k) != now.get(k)
    }
    assert not changed, (
        f"routes whose access changed or is undecided (recorded, now): {changed}. "
        "Decide who may call them, then run scripts/dev/caller_table.py --write."
    )


def test_a_gate_is_read_through_helpers_and_decorators():
    from fastapi import Request

    from yunshu_gateway.auth_guard import check_permission

    def helper(request):
        check_permission(request, "can_load_models")

    def wrap(fn):
        def inner(request: Request):
            return fn(request)

        return inner

    @wrap
    def route(request: Request):
        check_permission(request, "can_infer")

    assert ct.gates_of(route) == "infer"
    assert ct.gates_of(lambda request: None) == "none"


def test_with_no_auth_a_lan_caller_cannot_move_the_console(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from yunshu_console import app as console

    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    monkeypatch.setattr(
        "yunshu_common.keys.default_path", lambda: tmp_path / "keys.json"
    )
    monkeypatch.setattr(console, "_KEYS", None)
    # an engine with no auth: it serves its model list to anyone
    engine = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})),
        base_url="http://127.0.0.1:1",
    )
    app = console.create_app(
        "http://127.0.0.1:1", client=engine, poll=False, bind_host="0.0.0.0"
    )
    lan = TestClient(app, client=("192.168.1.9", 5000), base_url="http://192.168.1.2")
    assert lan.post("/v1/yunshu/console/engines", json={"url": None}).status_code == 403
    assert lan.get("/v1/yunshu/console/engines").status_code == 200  # reading stays
    # the request history the engine refuses to the LAN
    assert lan.get("/v1/yunshu/requests/history").status_code == 403
    here = TestClient(app, client=("127.0.0.1", 5000), base_url="http://127.0.0.1")
    # past the gate: this console follows a fixed engine
    assert (
        here.post("/v1/yunshu/console/engines", json={"url": None}).status_code == 409
    )
