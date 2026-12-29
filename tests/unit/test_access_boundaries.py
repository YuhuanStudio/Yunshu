"""Whose files and answers a caller reaches: the output folder of sandboxed code, stored files, local paths, cached
answers, sockets."""

import os
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient, WebSocketDisconnect

from yunshu_engine import settings
from yunshu_gateway import evals_runner, file_refs, files_store
from yunshu_gateway.middleware.rate_limit import RateLimitMiddleware
from yunshu_gateway.middleware.response_cache import ResponseCacheMiddleware
from yunshu_gateway.sandbox import files as cfiles
from yunshu_gateway.sandbox.containers import ContainerManager
from yunshu_gateway.sandbox.repl import WORKER_FILE


@pytest.fixture
def box(tmp_path):
    host = tmp_path / "host"
    host.mkdir()
    (host / "key.txt").write_text("secret")
    return ContainerManager(tmp_path / "boxes", 60).create(), host


def names(c, call="call", limit=10, **kw):
    return [(n, d) for n, _, d in cfiles.read_output_dir(c, call, limit, **kw)]


def test_the_output_folder_is_read_as_it_was_made(box):
    c, _ = box
    out = cfiles.make_output_dir(c, "call")
    (out / "a.txt").write_bytes(b"a")
    (out / "sub").mkdir()
    os.mkfifo(out / "pipe")
    (out / "b.txt").write_bytes(b"bb")
    assert names(c) == [("a.txt", b"a"), ("b.txt", b"bb")]
    assert names(c, limit=1) == [("a.txt", b"a")]
    assert names(c, max_bytes=1) == [("a.txt", b"a"), ("b.txt", None)]
    cfiles.drop_output_dir(c, "call")
    assert names(c) == [] and not out.exists()


def test_output_cleanup_needs_no_shutil_descriptor_support(box, monkeypatch):
    import shutil

    c, host = box
    out = cfiles.make_output_dir(c, "call")
    (out / "sub").mkdir()
    (out / "sub" / "data").write_bytes(b"x")
    (out / "sub" / "link").symlink_to(host, target_is_directory=True)

    def unavailable(*args, **kwargs):
        raise NotImplementedError("dir_fd unavailable on this platform")

    monkeypatch.setattr(shutil, "rmtree", unavailable)
    cfiles.drop_output_dir(c, "call")
    assert not out.exists()
    assert (host / "key.txt").read_text() == "secret"


def test_cleanup_refuses_a_directory_swapped_for_a_link_after_stat(box, monkeypatch):
    c, host = box
    out = cfiles.make_output_dir(c, "call")
    opened = os.open

    def replace(name, flags, *args, **kwargs):
        if name == "call":
            out.rmdir()
            out.symlink_to(host, target_is_directory=True)
        return opened(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", replace)
    cfiles.drop_output_dir(c, "call")
    assert (host / "key.txt").read_text() == "secret"


@pytest.mark.parametrize("swapped", ["the folder", "its parent", "a file", "nothing"])
def test_a_link_left_by_the_command_is_not_followed(box, swapped):
    c, host = box
    out = cfiles.make_output_dir(c, "call")
    if swapped == "the folder":
        out.rmdir()
        out.symlink_to(host)
    elif swapped == "its parent":
        (host / "call").mkdir()
        (host / "call" / "key.txt").write_text("secret")
        c.out.rename(c.path / "old")
        c.out.symlink_to(host)
    elif swapped == "a file":
        (out / "x").symlink_to(host / "key.txt")
        os.link(host / "key.txt", out / "y")
    else:
        out.rmdir()
    assert names(c) == []
    cfiles.drop_output_dir(c, "call")
    assert (host / "key.txt").read_text() == "secret"
    # the next call has a folder of its own again
    (cfiles.make_output_dir(c, "next") / "a").write_bytes(b"1")
    assert names(c, "next") == [("a", b"1")]
    assert not c.out.is_symlink()


def test_the_worker_replaces_a_link_and_never_writes_through_it(box):
    c, host = box
    (c.path / WORKER_FILE).symlink_to(host / "key.txt")
    cfiles.replace_own_file(c, WORKER_FILE, b"worker")
    assert (host / "key.txt").read_text() == "secret"
    assert (c.path / WORKER_FILE).read_bytes() == b"worker"
    assert not (c.path / WORKER_FILE).is_symlink()


def test_an_evaluation_reads_only_files_of_its_owner(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    files_store.reset_store()
    try:
        meta = files_store.get_store().put(
            b'{"item": {"q": 1}}\n', "d.jsonl", owner="key:a"
        )
        source, rows = {"type": "file_id", "id": meta["id"]}, [{"item": {"q": 1}}]
        assert evals_runner.source_rows(source, {}, ("key:a", False)) == rows
        assert evals_runner.source_rows(source, {}, ("owner", True)) == rows
        with pytest.raises(file_refs.FileRefError):
            evals_runner.source_rows(source, {}, ("key:b", False))
    finally:
        files_store.reset_store()


def test_a_reference_recording_is_a_file_of_the_media_folder(tmp_path, monkeypatch):
    from yunshu_gateway.routers.audio import TTSRequest

    media = tmp_path / "media"
    media.mkdir()
    (media / "a.wav").write_bytes(b"RIFF")
    monkeypatch.setenv("YUNSHU_MEDIA_DIR", str(media))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "other.wav").write_bytes(b"RIFF")

    def ask(ref):
        return TTSRequest(model="m", input="x", voice="alloy", ref_audio=ref).ref_audio

    assert ask(str(media / "a.wav")) == str((media / "a.wav").resolve())
    assert ask("a.wav") == str((media / "a.wav").resolve())  # below the media folder
    assert ask("other.wav") == str((media / "other.wav").resolve())  # never the cwd's
    for ref in (str(tmp_path / "other.wav"), "media/../other.wav"):
        with pytest.raises(ValueError, match="ref_audio"):
            ask(ref)
    monkeypatch.setattr(settings, "get_bool", lambda k: k == "YUNSHU_ALLOW_LOCAL_FILES")
    assert ask("other.wav") == "other.wav"


def test_a_cached_answer_stays_with_its_caller():
    calls = []

    async def answer(request):
        calls.append(request.headers.get("x-api-key"))
        return JSONResponse({"n": len(calls)})

    class Stamp:  # what the auth layer does, for any way a key can be sent
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            key = dict(scope["headers"]).get(b"x-api-key", b"").decode()
            scope.setdefault("state", {})["actor"] = f"key:{key}"
            await self.app(scope, receive, send)

    from yunshu_gateway.response_cache import ResponseCache

    app = Starlette(routes=[Route("/v1/chat/completions", answer, methods=["POST"])])
    app.state.registry = SimpleNamespace(generation=lambda: 1)
    app.state.response_cache = ResponseCache()
    app.state.response_cache._enabled = True
    app.add_middleware(ResponseCacheMiddleware)
    client = TestClient(Stamp(app))

    def ask(key):
        body = {"model": "m", "temperature": 0, "messages": []}
        return client.post("/v1/chat/completions", json=body, headers={"x-api-key": key}).json()["n"]  # fmt: skip

    assert (ask("a"), ask("a"), ask("b"), ask("a")) == (1, 1, 2, 1)


def test_a_socket_counts_against_the_limit_like_a_request():
    async def ws(socket):
        await socket.accept()
        await socket.close()

    app = Starlette(routes=[WebSocketRoute("/v1/realtime", ws)])
    client = TestClient(RateLimitMiddleware(app, rpm=2))
    for _ in range(2):
        with client.websocket_connect("/v1/realtime"):
            pass
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect("/v1/realtime"),
    ):
        pass
    assert refused.value.code == 1013


def test_an_entry_the_command_locked_does_not_keep_the_others(box):
    c, _ = box
    out = cfiles.make_output_dir(c, "call")
    locked = out / "locked"
    locked.mkdir()
    (locked / "in").write_bytes(b"x")
    for i in range(5):
        (out / f"f{i}").write_bytes(b"x")
    locked.chmod(0)
    try:
        cfiles.drop_output_dir(c, "call")
        assert [p.name for p in out.iterdir()] == ["locked"]
    finally:
        locked.chmod(0o700)
