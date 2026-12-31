"""Adversarial CPU checks for the backend review in SPEC-215."""

import asyncio
import contextlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from yunshu_gateway.security import key_store


def test_wrong_key_flood_stats_but_does_not_reread_an_unchanged_file(
    tmp_path, monkeypatch
):
    store = key_store.KeyStore(tmp_path / "keys.json")
    store.create("valid", ["infer"])
    store.has_keys()
    reads = []
    load = key_store.load_key_file

    def counted(path):
        reads.append(path)
        return load(path)

    monkeypatch.setattr(key_store, "load_key_file", counted)
    for n in range(2000):
        assert store.lookup(f"wrong-{n}") is None
    assert not reads


def test_unknown_lookups_beside_a_writer_keep_every_committed_key(tmp_path):
    path = tmp_path / "keys.json"
    reader, writer = key_store.KeyStore(path), key_store.KeyStore(path)
    _rec, original = writer.create("first", ["infer"])
    assert reader.lookup(original)

    def miss():
        for n in range(100):
            assert reader.lookup(f"wrong-{n}") is None
            assert reader.lookup(original)

    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(miss) for _ in range(3)]
        secrets = [writer.create(f"new-{n}", ["infer"])[1] for n in range(20)]
        for future in futures:
            future.result()
    assert all(reader.lookup(secret) for secret in secrets)
    assert len(key_store.KeyStore(path).list_keys()) == 21


async def test_mcp_reconnect_failures_wait_and_cancellation_stops_them(monkeypatch):
    from yunshu_engine import mcp_client

    conn = mcp_client.MCPServerConnection(mcp_client.MCPServerConfig("fake"))
    attempts = []
    reached = asyncio.Event()
    monkeypatch.setattr(mcp_client, "_RETRY_S", 0.01)
    monkeypatch.setattr(mcp_client, "_RETRY_MAX_S", 0.02)

    async def connect():
        attempts.append(asyncio.get_running_loop().time())
        if len(attempts) == 4:
            reached.set()
        raise RuntimeError("transient connection failure")

    monkeypatch.setattr(conn, "_connect_once", connect)
    task = asyncio.create_task(conn._keep())
    try:
        await asyncio.wait_for(reached.wait(), 2)
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    assert len(attempts) == 4
    assert all(b - a >= 0.009 for a, b in zip(attempts, attempts[1:], strict=False))


@pytest.mark.parametrize("times", [[None, 0.0, 1.0], [None, None]])
def test_video_frames_without_a_time_never_enter_a_time_comparison(times, monkeypatch):
    import av

    from yunshu_engine import video_sound

    frames = [
        SimpleNamespace(time=t, picture=str(i).encode()) for i, t in enumerate(times)
    ]

    class Container:
        streams = SimpleNamespace(video=[object()])

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def decode(self, _):
            return iter(frames)

    monkeypatch.setattr(av, "open", lambda _: Container())
    monkeypatch.setattr(video_sound, "_jpeg", lambda frame: frame.picture)
    found = video_sound._pictures("unused", [0.0, 1.0])
    # All-undated input keeps the existing last-frame approximation for missing samples.
    assert found == ([b"1", b"2"] if len(times) == 3 else [b"1", b"1"])


@pytest.mark.parametrize("status", [401, 403])
async def test_the_agent_credential_fallback_policy_is_explicit(status, monkeypatch):
    import httpx

    from yunshu_console.agent import lease

    client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(status))
    monkeypatch.setattr(
        lease.httpx, "AsyncClient", lambda **kw: client(transport=transport, **kw)
    )
    assert await lease.inference_credential(
        "http://engine.invalid", "configured-key", "s"
    ) == ("configured-key", None)
