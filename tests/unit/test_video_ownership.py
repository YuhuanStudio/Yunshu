"""A generated video belongs to the key that asked for it, like a stored file."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.api_keys_support import H
from tests.support.gateway_registry import registry
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers import videos
from yunshu_gateway.security import key_store


@pytest.fixture
def keys(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    store = key_store.configure(tmp_path / "keys.json")
    yield {
        n: store.create(n, ["admin" if n == "root" else "infer"])
        for n in ("a", "b", "root")
    }
    key_store._store = None


def test_another_keys_video_is_not_there(keys, tmp_path):
    app = FastAPI()
    app.state.registry = registry()
    app.add_middleware(AuthMiddleware)
    app.include_router(videos.router, prefix="/v1")
    app.state.video_store = videos.VideoStore(str(tmp_path / "v"))
    app.state.video_store.add(
        videos.VideoJob(
            id="video_1",
            model="m",
            prompt="p",
            seconds=1,
            size="1x1",
            seed=0,
            steps=None,
            owner=f"key:{keys['a'][0].id}",
        )
    )
    c = TestClient(app)
    a, b, root = (H(keys[n][1]) for n in ("a", "b", "root"))
    assert [v["id"] for v in c.get("/v1/videos", headers=a).json()["data"]] == [
        "video_1"
    ]
    assert c.get("/v1/videos", headers=b).json()["data"] == []
    for method, path in (("GET", ""), ("GET", "/content"), ("DELETE", "")):
        r = c.request(method, f"/v1/videos/video_1{path}", headers=b)
        assert r.status_code == 404
    assert c.get("/v1/videos/video_1", headers=root).status_code == 200
    assert c.delete("/v1/videos/video_1", headers=a).status_code == 200
