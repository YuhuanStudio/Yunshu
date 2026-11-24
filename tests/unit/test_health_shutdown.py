"""Tests for production health checks and graceful shutdown."""

import pytest
from fastapi.testclient import TestClient

from tests.support.engine_stub import loaded_engine


class TestHealthChecks:
    """Test health, readiness, and liveness probes."""

    @pytest.fixture(autouse=True)
    def _setup(self):
        import yunshu_gateway.main as _main
        from tests.support.gateway_registry import set_engine
        from yunshu_gateway.guards import active

        active.reset()

        self._engine = loaded_engine("test-model")
        set_engine(self._engine)
        self._main = _main

    def test_health_endpoint(self):
        from yunshu_gateway.main import create_app

        app = create_app()
        client = TestClient(app)

        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "engine" in data

    def test_liveness_probe(self):
        from yunshu_gateway.main import create_app

        app = create_app()
        client = TestClient(app)

        resp = client.get("/health/live")
        assert resp.status_code == 200
        data = resp.json()
        assert data["alive"] is True
        assert "state" in data
        assert data["state"] in ("running", "shutdown_requested", "shutting_down")

    def test_readiness_probe_with_model(self):
        from tests.support.gateway_registry import registry, set_engine
        from yunshu_gateway.main import create_app

        # Save and restore engine state
        old_engine = registry().get_engine()

        # Fresh engine to avoid shared state from other tests
        engine = loaded_engine("test-model")
        set_engine(engine)

        try:
            app = create_app()
            client = TestClient(app)

            resp = client.get("/health/ready")
            assert resp.status_code == 200
            data = resp.json()
            assert data["checks"]["model_loaded"] is True
            assert data["checks"]["gpu_memory_ok"] is True
            assert data["checks"]["not_shutting_down"] is True
            assert data["ready"] is True
        finally:
            set_engine(old_engine)

    def test_readiness_probe_no_model(self):
        from tests.support.gateway_registry import set_engine
        from yunshu_gateway.main import create_app

        set_engine(None)

        app = create_app()
        client = TestClient(app)

        resp = client.get("/health/ready")
        # a not-ready readiness probe must return HTTP 503 (LBs key off the
        # status code, not the body) — was 200 with ready=False (lying probe).
        assert resp.status_code == 503
        data = resp.json()
        assert data["checks"]["model_loaded"] is False
        assert data["ready"] is False


class TestRequestTracking:
    """Test request ID tracking and active request counting."""

    @pytest.fixture(autouse=True)
    def _setup(self):
        from tests.support.gateway_registry import set_engine

        self._engine = loaded_engine("test-model")
        set_engine(self._engine)

    def test_request_id_header(self):
        from yunshu_gateway.main import create_app

        app = create_app()
        client = TestClient(app)

        resp = client.get("/health", headers={"X-Request-ID": "my-custom-id"})
        assert resp.headers.get("X-Request-ID") == "my-custom-id"

    def test_request_id_auto_generated(self):
        from yunshu_gateway.main import create_app

        app = create_app()
        client = TestClient(app)

        resp = client.get("/api/v1/admin/models")
        request_id = resp.headers.get("X-Request-ID")
        assert request_id is not None
        assert request_id.startswith("req_")

    def test_active_requests_tracking(self):
        from yunshu_gateway.guards import active

        active.reset()

        from yunshu_gateway.main import create_app

        app = create_app()
        client = TestClient(app)

        client.get("/health")
        assert active.count == 0
