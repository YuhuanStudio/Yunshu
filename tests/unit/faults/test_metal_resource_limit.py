"""MLX's Metal live-buffer maximum (``Resource limit (499000) exceeded``) is a 507 with restart
guidance, never an opaque 500; a plain byte shortage keeps its own answer.

SPEC-192 row 4 (B-399): that maximum counts *buffers*, so no amount of freed bytes clears it and the
memory ledger — which judges on bytes — never fires on it. The answer therefore gives the cache's idle
checkpoints back before the client is told to restart, and says how many buffers went."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import fake_request, registry, set_engine

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _mgr  # noqa: E402
from yunshu_engine import apc_manager as mod  # noqa: E402
from yunshu_engine.apc_manager import SpillDiskStore  # noqa: E402
from yunshu_engine.exceptions import is_resource_count_failure  # noqa: E402
from yunshu_gateway import files_store  # noqa: E402
from yunshu_gateway.main import create_app  # noqa: E402

MLX_MSG = "[metal::malloc] Resource limit (499000) exceeded."


def test_detects_the_mlx_live_buffer_limit_only():
    assert is_resource_count_failure(RuntimeError(MLX_MSG))
    assert not is_resource_count_failure(RuntimeError("out of memory"))
    assert not is_resource_count_failure(
        RuntimeError("Resource limit (5) exceeded")
    )  # no metal


def test_live_buffer_limit_on_a_route_is_507_with_restart_guidance(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    files_store.reset_store()

    def boom(*_a, **_k):
        raise RuntimeError(MLX_MSG)

    monkeypatch.setattr(files_store.FileStore, "list", boom)
    with TestClient(create_app(), raise_server_exceptions=False) as c:
        r = c.get("/v1/files")
    files_store.reset_store()
    assert r.status_code == 507
    err = r.json()["error"]
    assert err["code"] == "gpu_resource_limit"
    assert "restart the server" in err["message"]


def _tokens(i: int) -> list[int]:
    return list(range(100 + 700 * i, 612 + 700 * i))


def _anchored(tmp_path, n: int):
    """``n`` checkpoints of the real cache classes, in RAM and held by the SSD tier."""
    from mlx_vlm.apc import _sequence_hash

    m = _mgr()
    disk = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    keys = []
    for i in range(n):
        toks = _tokens(i)
        cache = _cache(len(toks))
        key = _sequence_hash(tuple(toks), 0, m.block_size)
        assert disk.write_now(key, tuple(toks), 0, cache, True)
        disk.flush()
        m._exact_cache[key] = SimpleNamespace(
            prompt_cache=cache, token_ids=tuple(toks), extra_hash=0
        )
        m._anchors[key] = len(toks)
        m._anchor_sig[key] = (toks[-1], toks[len(toks) // 2])
        keys.append(key)
    m.disk = disk
    return m, keys


@pytest.fixture
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def test_the_cache_counts_the_buffers_it_holds(cpu_arrays, tmp_path):
    # what the cache can say about a count Metal keeps to itself: real cache classes, real arrays,
    # and a buffer two checkpoints alias counted once
    m, keys = _anchored(tmp_path, 3)
    assert m.held_buffers() > 0
    seen, leaves = set(), set()
    for entry in m._exact_cache.values():
        mod._cache_buffers(entry.prompt_cache, seen, leaves)
    one = mod._cache_buffers(m._exact_cache[keys[0]].prompt_cache, set(), set())
    assert one > 0, "a cache of real arrays reached no array at all"
    assert m.held_buffers() == len(leaves)
    assert m.held_buffers() <= 3 * one, (
        f"{m.held_buffers()} buffers for three checkpoints of {one} each"
    )
    # a buffer reached twice is counted once: the fixture's constant arrays are shared between the
    # three, and an entry that aliases the first one's cache adds nothing at all
    before = m.held_buffers()
    m._exact_cache[keys[1]] = SimpleNamespace(
        prompt_cache=m._exact_cache[keys[0]].prompt_cache, token_ids=(), extra_hash=0
    )
    assert m.held_buffers() < before, (before, m.held_buffers())


def test_idle_checkpoints_go_back_and_the_live_ones_stay(
    cpu_arrays, tmp_path, monkeypatch
):
    # the refusal is answered by giving back, not by restarting: the idle checkpoint goes, the one a
    # running row references and the one this request restores from do not, and the Metal buffers the
    # drop releases go back with it
    m, keys = _anchored(tmp_path, 3)
    m._head_keys = {keys[2]}
    m._retry_anchor = keys[1]
    released: list = []
    monkeypatch.setattr(mod, "release_freed_buffers", lambda n: released.append(n))
    before = m.held_buffers()

    gave = m.release_idle_checkpoints()

    assert gave["dropped"] == 1, gave
    assert list(m._exact_cache) == [keys[1], keys[2]], (
        "the checkpoint a live row needs or this request restores from was given back"
    )
    assert keys[0] in m._anchors, "a given-back checkpoint lost its registration"
    assert m.held_buffers() < before, (before, m.held_buffers())
    assert gave["buffers_before"] == before
    assert gave["buffers_after"] == m.held_buffers()
    assert released and released[0] >= mod.RELEASE_FREED_BYTES, released


def test_nothing_is_given_back_when_no_checkpoint_is_idle(
    cpu_arrays, tmp_path, monkeypatch
):
    # the whole cache is in use: the answer must not lose the conversations to clear a count
    m, keys = _anchored(tmp_path, 2)
    m._head_keys = set(keys)
    monkeypatch.setattr(mod, "release_freed_buffers", lambda n: None)

    gave = m.release_idle_checkpoints()

    assert gave["dropped"] == 0, gave
    assert list(m._exact_cache) == list(keys)


def test_the_route_gives_the_idle_cache_back_before_it_answers(tmp_path, monkeypatch):
    # the fake limit: a route that raises what Metal raises. The client still gets the 507 — the
    # release does not change the answer — but the cache has let its idle checkpoints go by then
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    files_store.reset_store()

    def boom(*_a, **_k):
        raise RuntimeError(MLX_MSG)

    monkeypatch.setattr(files_store.FileStore, "list", boom)
    calls: list = []
    engine = SimpleNamespace(
        apc_release_idle=lambda: (
            calls.append("release"),
            {"dropped": 2, "buffers_before": 900, "buffers_after": 40},
        )[1]
    )
    set_engine(engine)
    with TestClient(create_app(), raise_server_exceptions=False) as c:
        r = c.get("/v1/files")
    files_store.reset_store()
    assert r.status_code == 507
    assert calls == ["release"], (
        "the cache was never asked to give its idle checkpoints back"
    )
    assert r.json()["error"]["code"] == "gpu_resource_limit"


def test_a_cache_that_cannot_be_reached_still_answers_the_507(tmp_path, monkeypatch):
    # a test double or the ANE path has no apc_release_idle: the answer must not turn into a 500
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    files_store.reset_store()

    def boom(*_a, **_k):
        raise RuntimeError(MLX_MSG)

    monkeypatch.setattr(files_store.FileStore, "list", boom)
    set_engine(SimpleNamespace())
    with TestClient(create_app(), raise_server_exceptions=False) as c:
        r = c.get("/v1/files")
    files_store.reset_store()
    assert r.status_code == 507
    assert r.json()["error"]["code"] == "gpu_resource_limit"


def test_the_bytes_of_the_refusal_are_still_the_bytes_answer(tmp_path, monkeypatch):
    # a plain byte shortage is not this row: nothing is given back for it
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    files_store.reset_store()

    def boom(*_a, **_k):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(files_store.FileStore, "list", boom)
    calls: list = []
    set_engine(
        SimpleNamespace(apc_release_idle=lambda: calls.append("release") or None)
    )
    with TestClient(create_app(), raise_server_exceptions=False) as c:
        r = c.get("/v1/files")
    files_store.reset_store()
    assert r.status_code != 507 or calls == []


def _two_engines(calls: list, *, raises: str | None = None) -> tuple[object, object]:
    """Two loaded models with caches that answer (or the named one raises): the order of the calls is
    what the test reads."""

    def make(mid: str):
        def release():
            calls.append(mid)
            if mid == raises:
                raise RuntimeError("cache gone")
            return {"dropped": 2, "idle": 3, "buffers_before": 900, "buffers_after": 40}

        return SimpleNamespace(apc_release_idle=release)

    return make("b"), make("a")


def _multi_model(monkeypatch, *engines) -> None:
    """Put ``engines`` in the test registry's multi-model mode: every entry loaded, no pinned engine."""
    from yunshu_engine.model_manager import ModelEntry, ModelManager, ModelType

    reg = registry()
    mgr = ModelManager()
    for i, eng in enumerate(engines):
        mgr._entries[f"model-{i}"] = ModelEntry(
            model_id=f"model-{i}",
            model_path="/does/not/exist",
            model_type=ModelType.LLM,
            engine=eng,
            is_loaded=True,
            estimated_bytes=0,
        )
    monkeypatch.setattr(reg, "engine", None)
    monkeypatch.setattr(reg, "model_manager", mgr)


async def test_with_two_models_loaded_every_cache_gives_its_idle_checkpoints_back(
    monkeypatch, tmp_path
):
    # a live-buffer refusal counts buffers for the whole process, so one model's idle checkpoints
    # cannot clear another's: with two models loaded both caches have to be asked (B-399 row 4)
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    files_store.reset_store()
    calls: list = []
    b, a = _two_engines(calls)
    _multi_model(monkeypatch, b, a)

    def boom(*_a, **_k):
        raise RuntimeError(MLX_MSG)

    monkeypatch.setattr(files_store.FileStore, "list", boom)
    with TestClient(create_app(), raise_server_exceptions=False) as c:
        r = c.get("/v1/files")
    files_store.reset_store()
    assert r.status_code == 507
    assert sorted(calls) == ["a", "b"], (
        f"only {calls} were asked: with several models loaded the other cache stands"
    )
    assert r.json()["error"]["code"] == "gpu_resource_limit"


async def test_the_model_the_request_named_is_released_first(monkeypatch, tmp_path):
    # both caches go, and the one the request raised on goes first
    from yunshu_engine.request_tracker import current_request_info

    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    files_store.reset_store()
    calls: list = []
    b, a = _two_engines(calls)
    _multi_model(monkeypatch, b, a)
    reg = registry()
    reg.model_manager._entries["qwen-b"] = reg.model_manager._entries.pop("model-0")
    reg.model_manager._entries["qwen-a"] = reg.model_manager._entries.pop("model-1")

    from yunshu_gateway.error_handlers import _give_idle_cache_back

    token = current_request_info.set(SimpleNamespace(model="qwen-b"))
    try:
        gave = await _give_idle_cache_back(fake_request())
    finally:
        current_request_info.reset(token)
    assert calls == ["b", "a"], calls
    assert gave == {
        "dropped": 4,
        "idle": 6,
        "buffers_before": 1800,
        "buffers_after": 80,
        "engines": 2,
    }, gave


async def test_a_cache_that_raises_leaves_the_others_asking(monkeypatch, tmp_path):
    # one engine's release failing must not swallow the rest, nor turn the 507 into a 500
    from yunshu_engine.request_tracker import current_request_info

    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    files_store.reset_store()
    calls: list = []
    b, a = _two_engines(calls, raises="b")
    _multi_model(monkeypatch, b, a)
    reg = registry()
    reg.model_manager._entries["qwen-b"] = reg.model_manager._entries.pop("model-0")
    reg.model_manager._entries["qwen-a"] = reg.model_manager._entries.pop("model-1")
    from yunshu_gateway.error_handlers import _give_idle_cache_back

    token = current_request_info.set(SimpleNamespace(model="qwen-b"))
    try:
        gave = await _give_idle_cache_back(fake_request())
    finally:
        current_request_info.reset(token)
    assert calls == ["b", "a"], calls
    assert gave is not None and gave["dropped"] == 2 and gave["engines"] == 1, gave
