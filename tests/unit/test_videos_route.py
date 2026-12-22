"""The OpenAI-style Videos route (SPEC-41): create returns a queued video at once, progress and completion are polled,
the MP4 is downloaded from /content, a running job is cancelled by DELETE, limits are 400s, and a request for a model
no loaded engine serves is a 404. The engine is a fake that obeys the engine contract (``generate_video``)."""

from __future__ import annotations

import asyncio
import os
import time

import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry


class _Result:
    def __init__(self, path, seconds):
        self.path, self.seconds, self.timings = path, seconds, {"denoise": 1.0}


def _fake_engine():
    from yunshu_engine.h3.engine import H3VideoEngine

    engine = H3VideoEngine.__new__(H3VideoEngine)
    engine.calls = []  # type: ignore[attr-defined]
    engine.release = None  # type: ignore[attr-defined]

    async def generate_video(
        prompt,
        *,
        out_path,
        width,
        height,
        seconds,
        steps,
        seed,
        turbo,
        progress,
        cancel_event,
    ):
        engine.calls.append(
            {
                "prompt": prompt,
                "w": width,
                "h": height,
                "seconds": seconds,
                "steps": steps,
                "seed": seed,
                "turbo": turbo,
            }
        )
        for i in range(10):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("stopped at a step boundary")
            progress(i / 10, "denoise")
            await asyncio.sleep(0.02 if engine.release is None else 0.0)
            while engine.release is not None and not engine.release.is_set() and i == 3:
                await asyncio.sleep(0.01)
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError("stopped at a step boundary")
        with open(out_path, "wb") as fh:
            fh.write(b"\x00\x00\x00\x18ftypmp42")
        return _Result(out_path, 5.04)

    engine.generate_video = generate_video  # type: ignore[method-assign]
    return engine


class _Entry:
    def __init__(self, engine):
        self.is_loaded, self.model_id, self.engine = True, "MiniMax-H3", engine


class _Manager:
    def __init__(self, engine):
        self._e = engine

    def list_entries(self):
        return [_Entry(self._e)]

    async def get_engine(self, model):
        return self._e


@pytest.fixture
def client(monkeypatch, tmp_path):
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    engine = _fake_engine()
    monkeypatch.setattr(registry(), "model_manager", _Manager(engine))
    from yunshu_gateway.main import create_app
    from yunshu_gateway.routers.videos import VideoStore

    app = create_app()
    app.state.video_store = VideoStore(str(tmp_path / "videos"))
    with TestClient(app, raise_server_exceptions=False) as c:
        c.engine = engine  # type: ignore[attr-defined]
        yield c
    os.environ.pop("YUNSHU_AUTH_DISABLED", None)


def _wait(client, vid, status, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        body = client.get(f"/v1/videos/{vid}").json()
        if body["status"] == status:
            return body
        time.sleep(0.02)
    raise AssertionError(f"video stayed {body['status']}")


def test_create_poll_download(client):
    r = client.post(
        "/v1/videos",
        json={
            "model": "MiniMax-H3",
            "prompt": "a fox",
            "seconds": "5",
            "size": "768x448",
            "seed": 3,
        },
    )
    assert r.status_code == 200, r.text
    v = r.json()
    assert (
        v["object"] == "video"
        and v["status"] == "queued"
        and v["id"].startswith("video_")
    )
    assert v["seconds"] == "5" and v["size"] == "768x448"
    done = _wait(client, v["id"], "completed")
    assert done["progress"] == 100 and done["completed_at"] and done["error"] is None
    call = client.engine.calls[0]
    assert (call["w"], call["h"], call["seconds"], call["seed"]) == (768, 448, 5.0, 3)
    c = client.get(f"/v1/videos/{v['id']}/content")
    assert (
        c.status_code == 200
        and c.headers["content-type"] == "video/mp4"
        and c.content.startswith(b"\x00\x00\x00\x18ftyp")
    )
    assert [x["id"] for x in client.get("/v1/videos").json()["data"]] == [v["id"]]


def test_content_of_unfinished_video_is_409_and_unknown_is_404(client):
    client.engine.release = __import__("threading").Event()
    v = client.post("/v1/videos", json={"prompt": "x"}).json()
    assert client.get(f"/v1/videos/{v['id']}/content").status_code == 409
    assert client.get("/v1/videos/video_nope").status_code == 404
    client.engine.release.set()
    _wait(client, v["id"], "completed")


def test_delete_cancels_a_running_job(client):
    import threading

    client.engine.release = (
        threading.Event()
    )  # holds the fake at step 3 until cancelled
    v = client.post("/v1/videos", json={"prompt": "x"}).json()
    end = time.time() + 5
    while (
        client.get(f"/v1/videos/{v['id']}").json()["status"] != "in_progress"
        and time.time() < end
    ):
        time.sleep(0.02)
    d = client.delete(f"/v1/videos/{v['id']}")
    assert d.status_code == 200 and d.json() == {
        "id": v["id"],
        "object": "video.deleted",
        "deleted": True,
    }
    assert client.get(f"/v1/videos/{v['id']}").status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": "x", "seconds": "2"},
        {"prompt": "x", "seconds": "20"},
        {"prompt": "x", "seconds": "banana"},
        {"prompt": "x", "size": "700x400"},
        {"prompt": "x", "size": "2048x1152"},
        {"prompt": "x", "size": "big"},
        {"prompt": "x", "num_inference_steps": 0},
    ],
)
def test_bad_requests_are_400(client, body):
    r = client.post("/v1/videos", json=body)
    assert r.status_code in (400, 422), r.text
    assert client.engine.calls == []


def test_image_to_video_and_remix_are_named_501s(client):
    assert (
        client.post(
            "/v1/videos", json={"prompt": "x", "input_reference": "abc"}
        ).status_code
        == 501
    )
    assert client.post("/v1/videos/video_x/remix").status_code == 501


def test_no_h3_engine_is_404(monkeypatch, tmp_path):
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    try:

        class _Empty:
            def list_entries(self):
                return []

            async def get_engine(self, model):
                raise KeyError(model)

        monkeypatch.setattr(registry(), "model_manager", _Empty())
        from yunshu_gateway.main import create_app

        with TestClient(create_app(), raise_server_exceptions=False) as c:
            r = c.post("/v1/videos", json={"prompt": "x"})
            assert r.status_code == 404 and "not found" in r.text
    finally:
        os.environ.pop("YUNSHU_AUTH_DISABLED", None)


def test_the_openai_sdk_multipart_create_is_accepted(client):
    """``client.videos.create()`` always sends multipart/form-data."""
    c = client[0] if isinstance(client, tuple) else client
    r = c.post(
        "/v1/videos",
        files=[("prompt", (None, "a cat")), ("seconds", (None, "5"))],
    )
    assert r.status_code == 200, r.text
    assert r.json()["status"] in ("queued", "in_progress", "completed")
    r = c.post("/v1/videos", files=[("seconds", (None, "5"))])
    assert r.status_code == 400
    r = c.post(
        "/v1/videos",
        files=[("prompt", (None, "a cat")), ("input_reference", ("a.png", b"x"))],
    )
    assert r.status_code == 501
