"""A model that fails to load leaves the server up, with a stated reason."""

from fastapi.testclient import TestClient

from yunshu_gateway.lifespan import describe_load_error
from yunshu_gateway.main import create_app


def test_describe_missing_path():
    msg = describe_load_error("/x/y", FileNotFoundError("No such file or directory"))
    assert "/x/y" in msg and "not found" in msg


def test_describe_truncated_weights():
    exc = RuntimeError("[load_safetensors] invalid data offsets; incomplete download")
    assert "yunshu pull" in describe_load_error("m", exc)


def test_describe_out_of_memory():
    assert "not enough memory" in describe_load_error("m", MemoryError("out of memory"))


def _failed_app(error):
    from tests.support.gateway_registry import set_engine

    set_engine(None)
    app = create_app()
    app.state.load_error = error
    return app


def test_ready_gives_a_stranger_a_code_not_the_path_or_exception():
    # S2: the public probe returned the load error (model path, exception text) to any LAN caller.
    err = "/Users/me/models/secret-m: model path not found; check the path"
    r = TestClient(_failed_app(err), client=("192.168.1.9", 5555)).get("/health/ready")
    assert r.status_code == 503
    body = r.json()
    assert body["reason_code"] == "model_not_found" and "reason" not in body
    assert "/Users" not in r.text


def test_ready_gives_the_full_reason_to_loopback_and_to_a_token(monkeypatch):
    err = "m: RuntimeError: boom (see the server log)"
    local = TestClient(
        _failed_app(err), client=("127.0.0.1", 5555), base_url="http://127.0.0.1"
    )
    assert local.get("/health/ready").json()["reason"].endswith("(see the server log)")
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "t" * 32)
    lan = TestClient(_failed_app(err), client=("192.168.1.9", 5555))
    assert "reason" not in lan.get("/health/ready").json()
    r = lan.get("/health/ready", headers={"Authorization": "Bearer " + "t" * 32})
    assert (
        r.json()["reason"].endswith("(see the server log)")
        and r.json()["reason_code"] == "load_failed"
    )


def test_rate_limit_is_off_by_default():
    from yunshu_engine import settings

    assert settings.get("YUNSHU_RATE_LIMIT_RPM") == 0
