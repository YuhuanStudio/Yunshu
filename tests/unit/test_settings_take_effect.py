"""Turning a setting changes something (B-176): one flip and one observation for settings no other test names.

Settings whose only reader loads MLX are in ``test_settings_take_effect_metal.py`` (run through gpuq)."""

from __future__ import annotations

import asyncio
import re
import sys
import types
from pathlib import Path

import pytest

from yunshu_engine import settings

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    settings.clear_overrides()
    yield
    settings.clear_overrides()


def _set(monkeypatch, name: str, value) -> None:
    monkeypatch.setenv(name, str(value))


def test_every_setting_is_read_somewhere():
    """A registered name nothing outside the registry reads is a dead switch: delete it."""
    code = "".join(
        p.read_text()
        for p in (ROOT / "python").rglob("*.py")
        if p.name != "settings.py"
    )
    dead = [n for n in settings.REGISTRY if not re.search(rf"\b{n}\b", code)]
    assert dead == []


def test_every_setting_is_named_by_a_test():
    """A new setting comes with a test that turns it."""
    text = "".join(p.read_text() for p in (ROOT / "tests").rglob("*.py"))
    missing = {n for n in settings.REGISTRY if not re.search(rf"\b{n}\b", text)}
    # no flip test yet, the reader sits inside a model load or needs the Neural Engine: shrink-only
    unproven = {
        "YUNSHU_ANE" + "_FFN_TRACE",
        "YUNSHU_" + "PREFILL_BUFFER_CACHE_GB",
        "YUNSHU_" + "VISION_CACHE_GB",
    }
    assert missing - unproven == set()
    assert unproven <= missing, "now tested: drop it from the list"


def test_history_hours_size_the_ring_and_zero_stops_it(monkeypatch):
    from yunshu_gateway import history

    monkeypatch.setattr(history, "_SAMPLER", None)
    monkeypatch.setattr(history.Sampler, "start", lambda self: None)
    _set(monkeypatch, "YUNSHU_HISTORY_INTERVAL_S", 60)
    _set(monkeypatch, "YUNSHU_HISTORY_HOURS", 0)
    assert history.start_from_settings() is None
    _set(monkeypatch, "YUNSHU_HISTORY_HOURS", 2)
    assert history.start_from_settings().ring.capacity == 120


def test_telemetry_interval_reaches_the_sampler(monkeypatch):
    from yunshu_engine.telemetry import sampler

    made = []
    fake = lambda interval: (
        made.append(interval) or types.SimpleNamespace(start=lambda: None)
    )
    monkeypatch.setattr(sampler, "HostSampler", fake)
    monkeypatch.setattr(sampler, "_SERVICE", None)
    _set(monkeypatch, "YUNSHU_TELEMETRY", "on")
    _set(monkeypatch, "YUNSHU_TELEMETRY_INTERVAL_S", 7)
    sampler.start()
    assert made == [7.0]


@pytest.mark.parametrize(
    ("name", "value", "field", "expected"),
    [
        ("YUNSHU_LOG_MAX_MB", 2, "max_bytes", 2 * 1024 * 1024),
        ("YUNSHU_LOG_RETENTION_DAYS", 3, "retention_s", 3 * 86400.0),
        ("YUNSHU_LOG_ROTATE_HOURS", 5, "interval_s", 5 * 3600.0),
    ],
)
def test_log_rotation_policy_follows_its_settings(
    monkeypatch, name, value, field, expected
):
    from yunshu_engine.log_rotation import Policy

    assert getattr(Policy.from_settings(), field) != expected
    _set(monkeypatch, name, value)
    assert getattr(Policy.from_settings(), field) == expected


def test_serve_log_size_and_count(monkeypatch, tmp_path):
    from yunshu_gateway import serve_log

    monkeypatch.setattr(serve_log, "_instance", None)
    _set(monkeypatch, "YUNSHU_SERVE_LOG", 1)
    _set(monkeypatch, "YUNSHU_SERVE_LOG_DIR", tmp_path)
    _set(monkeypatch, "YUNSHU_SERVE_LOG_MAX_MB", 1)
    _set(monkeypatch, "YUNSHU_SERVE_LOG_KEEP", 2)
    log = serve_log.get_log()
    assert (log.max_bytes, log.keep) == (1024 * 1024, 2)
    _set(monkeypatch, "YUNSHU_SERVE_LOG_KEEP", 5)
    assert serve_log.get_log().keep == 5


def test_arm_labels_the_requests(monkeypatch):
    from yunshu_gateway import serve_log

    monkeypatch.setattr(serve_log, "_arm_override", None)
    assert serve_log.current_arm() is None
    _set(monkeypatch, "YUNSHU_ARM", "candidate-a")
    assert serve_log.current_arm() == "candidate-a"


def test_resident_activity_file_and_its_timeout(monkeypatch, tmp_path):
    from yunshu_gateway import resident_activity as ra

    path = sorted(ra.TRACKED_PATHS)[0]
    reached, sent = [], []

    async def app(scope, receive, send):
        reached.append(1)

    async def send(message):
        sent.append(message)

    call = lambda: asyncio.run(
        ra.ResidentActivityMiddleware(app)({"type": "http", "path": path}, None, send)
    )
    call()
    assert reached == [1]  # off: straight through
    marker = tmp_path / "activity.json"
    _set(monkeypatch, "YUNSHU_RESEARCH_ACTIVITY_FILE", marker)
    _set(monkeypatch, "YUNSHU_RESEARCH_PAUSE_TIMEOUT_S", 0.05)
    call()  # nobody acknowledges within the timeout
    assert marker.exists() and reached == [1]
    assert sent[0]["status"] == 503


def test_files_total_quota(monkeypatch, tmp_path):
    from yunshu_gateway import files_store

    _set(monkeypatch, "YUNSHU_FILES_DIR", tmp_path)
    files_store.reset_store()
    try:
        assert files_store.get_store().max_total_bytes == int(
            settings.get("YUNSHU_FILES_MAX_TOTAL_BYTES")
        )
        _set(monkeypatch, "YUNSHU_FILES_MAX_TOTAL_BYTES", 4)
        assert files_store.get_store().max_total_bytes == 4
    finally:
        files_store.reset_store()


@pytest.mark.parametrize("where", ["audit", "auth"])
def test_actor_identity_names_the_owner(monkeypatch, where):
    from yunshu_gateway import audit
    from yunshu_gateway.middleware import auth

    who = audit._default_actor if where == "audit" else auth._owner_identity
    assert who() == "owner"
    _set(monkeypatch, "YUNSHU_ACTOR_IDENTITY", "ada")
    assert who() == "ada"


def test_hf_endpoint_reaches_the_server_processes(monkeypatch):
    from yunshu_cli.serve import _child_env

    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    assert "HF_ENDPOINT" not in _child_env({}, "127.0.0.1", None, None, None)
    _set(monkeypatch, "YUNSHU_HF_ENDPOINT", "https://mirror.example")
    env = _child_env({}, "127.0.0.1", None, None, None)
    assert env["HF_ENDPOINT"] == "https://mirror.example"


def test_keep_alive_timeout_reaches_uvicorn(monkeypatch, tmp_path):
    import importlib

    import uvicorn
    from typer.testing import CliRunner

    from yunshu_cli import app

    serve = importlib.import_module("yunshu_cli.serve")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(serve, "_check_bind_address", lambda *a: None)
    monkeypatch.setattr(serve, "_start_console_sibling", lambda *a: None)
    monkeypatch.setattr(serve, "_rotate_service_log", lambda: None)
    monkeypatch.setattr(serve, "export_environment", lambda env: None)
    monkeypatch.setenv("YUNSHU_HF_CACHE_MODELS", "0")
    seen = []
    monkeypatch.setattr(
        uvicorn, "run", lambda *a, **kw: seen.append(kw["timeout_keep_alive"])
    )
    _set(monkeypatch, "YUNSHU_KEEP_ALIVE_TIMEOUT", 33)
    r = CliRunner().invoke(app, ["serve", "--port", "18999"])
    assert r.exit_code == 0, r.output
    assert seen == [33]


def test_video_sampling_bounds(monkeypatch):
    """fps and the two ceilings reach the frame loader (the decoder itself is faked: it loads MLX)."""
    from yunshu_engine import video_input

    asked = {}

    class Sampling:
        def __init__(self, fps=1.0, min_frames=1, max_frames=1000, frame_factor=2):
            self.fps, self.min_frames = fps, min_frames
            self.max_frames, self.frame_factor = max_frames, frame_factor

    def resolve(processor, overrides):
        return Sampling(**overrides)

    def load(path, sampling, frame_sampler=None):
        asked["sampling"] = sampling
        return [], {}

    utils = types.SimpleNamespace(
        VideoSampling=Sampling, load_video=load, resolve_video_sampling=resolve
    )
    monkeypatch.setitem(sys.modules, "mlx_vlm.utils", utils)

    class Capture:
        def __init__(self, path):
            pass

        def isOpened(self):
            return True

        def get(self, prop):
            return 4000.0  # 4000 x 4000 x 3 bytes a frame: 48 MB

        def release(self):
            pass

    cv2 = types.SimpleNamespace(
        VideoCapture=Capture,
        CAP_PROP_FRAME_HEIGHT=1,
        CAP_PROP_FRAME_WIDTH=2,
        CAP_PROP_FRAME_COUNT=3,
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2)

    def run():
        video_input.load_video_file(types.SimpleNamespace(), "v.mp4")
        return asked["sampling"]

    _set(monkeypatch, "YUNSHU_VIDEO_DECODE_MB", 3000)
    base = run()
    _set(monkeypatch, "YUNSHU_VIDEO_FPS", 4)
    assert run().fps == 4.0 and base.fps != 4.0
    _set(monkeypatch, "YUNSHU_VIDEO_MAX_FRAMES", 6)
    assert run().max_frames == 6
    _set(monkeypatch, "YUNSHU_VIDEO_DECODE_MB", 16)  # not room for one such frame
    assert run().max_frames == 2


@pytest.mark.parametrize(
    ("name", "apply", "variable", "state"),
    [
        (
            "YUNSHU_MLX_MAX_OPS_PER_BUFFER",
            "apply_ops_cap",
            "MLX_MAX_OPS_PER_BUFFER",
            "_applied",
        ),
        (
            "YUNSHU_MLX_MAX_MB_PER_BUFFER",
            "apply_mb_cap",
            "MLX_MAX_MB_PER_BUFFER",
            "_mb_applied",
        ),
    ],
)
def test_metal_buffer_caps(monkeypatch, name, apply, variable, state):
    from yunshu_engine import mlx_env

    monkeypatch.setattr(mlx_env, state, [])
    monkeypatch.delenv(variable, raising=False)
    _set(monkeypatch, name, 123)
    args = (None,) if apply == "apply_ops_cap" else ()
    assert getattr(mlx_env, apply)(*args) == "123"
    import os

    assert os.environ.pop(variable) == "123"


def test_icon_lookup_switch_reaches_the_resolver(monkeypatch):
    from yunshu_gateway.routers.yunshu import icons

    seen = []
    monkeypatch.setattr(icons, "check_permission", lambda *a: None)
    monkeypatch.setattr(
        icons, "resolve", lambda kind, name, cache, lookup: seen.append(lookup)
    )
    for value in ("0", "1"):
        _set(monkeypatch, "YUNSHU_ICON_LOOKUP", value)
        with pytest.raises(Exception, match="Icon unavailable"):
            icons.icon("site", "example.com", None)
    assert seen == [False, True]


def test_marginalia_key_configures_the_provider(monkeypatch):
    from yunshu_gateway.server_tools import catalog

    def configured():
        (row,) = [r for r in catalog.provider_rows() if r["id"] == "marginalia"]
        return row["configured"]

    assert not configured()
    _set(monkeypatch, "YUNSHU_MARGINALIA_API_KEY", "k")
    assert configured()


@pytest.mark.parametrize("pages", [1, 3])
def test_web_research_pages_and_budget(monkeypatch, pages):
    from yunshu_gateway.server_tools.research import pipeline
    from yunshu_gateway.server_tools.search import SearchResult

    fetched = []

    async def page(url, **kwargs):
        fetched.append(url)
        await asyncio.sleep(0)
        raise OSError("no network in a test")

    monkeypatch.setattr(pipeline, "page", page)
    results = [
        SearchResult(title="t", url=f"https://e/{i}", snippet="s") for i in range(5)
    ]
    _set(monkeypatch, "YUNSHU_WEB_RESEARCH_PAGES", pages)
    asyncio.run(pipeline.enrich("q", results))
    assert len(fetched) == pages

    waited = []
    real = asyncio.wait

    async def wait(tasks, timeout=None):
        waited.append(timeout)
        return await real(tasks, timeout=timeout)

    monkeypatch.setattr(pipeline.asyncio, "wait", wait)
    _set(monkeypatch, "YUNSHU_WEB_RESEARCH_BUDGET", 0.5)
    asyncio.run(pipeline.enrich("q", results))
    assert waited[0] <= 0.5


def test_web_research_model_is_the_one_asked_for_vectors(monkeypatch):
    from yunshu_gateway.server_tools.research import rank

    asked = []
    engines = types.SimpleNamespace(
        model_manager=types.SimpleNamespace(get_entry=asked.append)
    )
    assert asyncio.run(rank.local_vectors(engines, ["x"])) is None and asked == []
    _set(monkeypatch, "YUNSHU_WEB_RESEARCH_MODEL", "small-embedder")
    assert asyncio.run(rank.local_vectors(engines, ["x"])) is None
    assert asked == ["small-embedder"]


def test_realtime_audio_input_choice(monkeypatch):
    from yunshu_gateway.realtime import heard_audio
    from yunshu_gateway.realtime.session import RealtimeSession

    monkeypatch.setattr(heard_audio, "audio_mode", lambda engine: "direct-mode")
    fake = types.SimpleNamespace(session=types.SimpleNamespace(input_audio_mode=None))
    hears = lambda: RealtimeSession._hears(fake, object())
    assert hears() is None
    _set(monkeypatch, "YUNSHU_REALTIME_AUDIO_INPUT", "direct")
    assert hears() == "direct-mode"


def test_realtime_vad_and_turn_model_paths(monkeypatch):
    from yunshu_engine import vad as engine_vad
    from yunshu_gateway.realtime import semantic_turn, vad

    loaded = []
    monkeypatch.setattr(vad, "_silero_vad", None)
    monkeypatch.setattr(
        engine_vad, "load_silero", lambda p: loaded.append(p) or "model"
    )
    _set(monkeypatch, "YUNSHU_REALTIME_VAD", "silero")
    _set(monkeypatch, "YUNSHU_REALTIME_VAD_MODEL", "/models/silero")
    assert vad._get_silero_vad() == "model" and loaded == ["/models/silero"]

    assert semantic_turn.load_turn_model() is None and not semantic_turn._model_cache
    tried = []
    fake = types.SimpleNamespace(
        load_checkpoint=lambda p: (
            tried.append(p) or (_ for _ in ()).throw(OSError("absent"))
        )
    )
    monkeypatch.setitem(sys.modules, "yunshu_engine.turn_detect.loader", fake)
    monkeypatch.setitem(
        sys.modules,
        "yunshu_engine.turn_detect.audio_mel",
        types.SimpleNamespace(MelCalibration=None),
    )
    monkeypatch.setattr(semantic_turn, "_model_cache", {})
    _set(monkeypatch, "YUNSHU_REALTIME_TURN_MODEL", "/models/atd")
    assert semantic_turn.load_turn_model() is None
    assert [str(p) for p in tried] == ["/models/atd"]


def test_console_engine_ports_and_history_size(monkeypatch, tmp_path):
    from yunshu_console import app as console

    seen = {}
    monkeypatch.setattr(
        console, "Poller", lambda url, *a, **kw: seen.setdefault("url", url)
    )
    monkeypatch.setattr(console, "create_app", lambda *a, **kw: None)
    monkeypatch.setattr(
        console, "Discovery", lambda urls, **kw: seen.setdefault("urls", urls)
    )
    monkeypatch.setattr(console, "open_store", lambda path=None: None)
    _set(monkeypatch, "YUNSHU_CONSOLE_ENGINE", "http://127.0.0.1:18999")
    console.build_from_settings()
    assert seen.pop("url") == "http://127.0.0.1:18999" and "urls" not in seen
    _set(monkeypatch, "YUNSHU_CONSOLE_ENGINE", "auto")
    _set(monkeypatch, "YUNSHU_CONSOLE_DISCOVER_PORTS", "18991")
    console.build_from_settings()
    assert any(u.endswith(":18991") for u in seen["urls"])
    monkeypatch.undo()

    kw = {}
    monkeypatch.setattr(console, "HistoryStore", lambda db, fields, **k: kw.update(k))
    _set(monkeypatch, "YUNSHU_CONSOLE_DB", tmp_path / "h.sqlite")
    _set(monkeypatch, "YUNSHU_CONSOLE_DB_MAX_MB", 3)
    console.open_store()
    assert kw["max_bytes"] == 3 * 1048576


def test_slow_request_threshold_sets_the_warning_line(monkeypatch, caplog, tmp_path):
    import importlib.util

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    def warned() -> bool:
        # the threshold is read when the module is imported: a fresh copy is what a server start sees
        spec = importlib.util.find_spec("yunshu_gateway.middleware.request_logging")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        app = FastAPI()
        app.add_api_route("/x", lambda: {})
        app.add_middleware(module.RequestLoggingMiddleware)
        caplog.clear()
        TestClient(app).get("/x")
        return any("SLOW_REQUEST" in r.getMessage() for r in caplog.records)

    _set(monkeypatch, "YUNSHU_SLOW_REQUEST_THRESHOLD", 3600)
    assert not warned()
    _set(monkeypatch, "YUNSHU_SLOW_REQUEST_THRESHOLD", 0)
    assert warned()


def test_slow_request_threshold_flag_reaches_the_setting(monkeypatch, tmp_path):
    import importlib

    import uvicorn
    from typer.testing import CliRunner

    from yunshu_cli import app

    serve = importlib.import_module("yunshu_cli.serve")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(serve, "_check_bind_address", lambda *a: None)
    monkeypatch.setattr(serve, "_start_console_sibling", lambda *a: None)
    monkeypatch.setattr(serve, "_rotate_service_log", lambda: None)
    monkeypatch.setattr(serve, "export_environment", lambda env: None)
    monkeypatch.setenv("YUNSHU_HF_CACHE_MODELS", "0")
    seen = []
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda *a, **kw: seen.append(settings.get("YUNSHU_SLOW_REQUEST_THRESHOLD")),
    )
    r = CliRunner().invoke(
        app, ["serve", "--port", "18999", "--slow-request-threshold", "7"]
    )
    assert r.exit_code == 0, r.output
    assert seen == [7.0]


def _verify_stack(monkeypatch) -> dict:
    """The verify-stack serving route on a fake model, every kernel install replaced; what the two installs got."""
    from yunshu_engine import ane_ffn_runtime, serving_kernels
    from yunshu_engine.kernels import (
        attn_prefill,
        batch_invariant,
        omlx,
        sgate_rowwise,
    )
    from yunshu_engine.kernels.tensorfold import lane_qmm

    seen: dict = {"attention": 0, "minimum_rows": None}

    def attention(lm):
        seen["attention"] += 1
        return True

    monkeypatch.setattr(omlx, "apply", lambda model, verifier, drafter: {})
    monkeypatch.setattr(omlx, "invariant_providers", lambda: ())
    monkeypatch.setattr(batch_invariant, "install", lambda *a, **kw: {})
    monkeypatch.setattr(lane_qmm, "ready", lambda: False)
    monkeypatch.setattr(attn_prefill, "enable", attention)
    monkeypatch.setattr(attn_prefill, "arithmetic_id", lambda: "attention")
    monkeypatch.setattr(sgate_rowwise, "install", lambda lm: 0)
    monkeypatch.setattr(serving_kernels, "gdn_prefill_chunked", lambda mode: None)
    monkeypatch.setattr(serving_kernels, "split_prefill_ready", lambda *a, **kw: True)
    monkeypatch.setattr(
        ane_ffn_runtime,
        "install",
        lambda *a, **kw: seen.update(minimum_rows=kw["minimum_rows"]),
    )
    hooks = types.SimpleNamespace(
        family=None,
        exact_speculative_verifier=lambda lm: object(),
        install_split_prefill=lambda lm: "split",
        ane_ffn_targets=lambda: (),
    )
    lm = types.SimpleNamespace(named_modules=list)
    setup = serving_kernels._Setup(
        None, lm, hooks, None, "", "model", None, 0, block=None
    )
    serving_kernels._route_verify_stack(setup)
    return seen


def test_prefill_attention_choice_decides_the_tile_install(monkeypatch):
    _set(monkeypatch, "YUNSHU_PREFILL_ATTENTION", "stock")
    assert _verify_stack(monkeypatch)["attention"] == 0
    _set(monkeypatch, "YUNSHU_PREFILL_ATTENTION", "tile")
    assert _verify_stack(monkeypatch)["attention"] == 1


def test_ane_ffn_min_rows_reaches_the_split_install(monkeypatch):
    _set(monkeypatch, "YUNSHU_ANE_FFN_SPLIT", "splash")
    _set(monkeypatch, "YUNSHU_ANE_FFN_CACHE", "/nowhere")
    _set(monkeypatch, "YUNSHU_ANE_FFN_MIN_ROWS", 777)
    assert _verify_stack(monkeypatch)["minimum_rows"] == 777


def test_omni_thinker_cap_is_the_setting_unless_given(monkeypatch):
    from yunshu_engine.omni_engine import OmniEngine

    _set(monkeypatch, "YUNSHU_OMNI_THINKER_MAX", 33)
    assert OmniEngine("m").thinker_max == 33
    assert OmniEngine("m", thinker_max_new_tokens=5).thinker_max == 5


def test_web_search_result_count_is_what_the_provider_is_asked_for(monkeypatch):
    from yunshu_gateway.server_tools import search

    asked = []

    class Provider:
        name = "fake"

        async def search(self, query, *, limit, client, **kw):
            asked.append(limit)
            return []

    monkeypatch.setattr(search, "get_provider", lambda: Provider())
    monkeypatch.setattr(search, "_search_cache", type(search._search_cache)())
    for count in (2, 9):
        _set(monkeypatch, "YUNSHU_WEB_SEARCH_RESULTS", count)
        asyncio.run(search.run_search(f"q{count}", enrich_results=False))
    assert asked == [2, 9]


def test_mcp_reply_size_cap_is_the_setting(monkeypatch):
    from yunshu_engine.mcp_connection import McpConnection

    _set(monkeypatch, "YUNSHU_MCP_CONNECTOR_MAX_BYTES", 4096)
    assert McpConnection("https://example.invalid/mcp").max_bytes == 4096


def test_console_discovery_interval_reaches_the_prober(monkeypatch):
    from yunshu_console import app as console

    seen = []
    monkeypatch.setattr(console, "Poller", lambda *a, **kw: None)
    monkeypatch.setattr(console, "create_app", lambda *a, **kw: None)
    monkeypatch.setattr(
        console, "Discovery", lambda urls, **kw: seen.append(kw["interval_s"])
    )
    monkeypatch.setattr(console, "open_store", lambda path=None: None)
    _set(monkeypatch, "YUNSHU_CONSOLE_ENGINE", "auto")
    _set(monkeypatch, "YUNSHU_CONSOLE_DISCOVER_PORTS", "18991")
    _set(monkeypatch, "YUNSHU_CONSOLE_DISCOVER_S", 9)
    console.build_from_settings()
    assert seen == [9.0]
