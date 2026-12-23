"""Gateway lifespan: startup validation, model load, background services, graceful shutdown."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI

from yunshu_engine import settings, stop_budget
from yunshu_engine.exceptions import ModelLoadError
from yunshu_engine.model_discovery import hf_repo_id_for, resolve_model_ref
from yunshu_engine.paths import models_dir

from . import pause_file
from .guards import active
from .health import ServerState

logger = logging.getLogger(__name__)


# Default model (YUNSHU_MODEL) or None (requires explicit load via API). A name
# under the models directory or a repo id already in the Hugging Face cache
# resolves to that local folder, so nothing is downloaded again.
DEFAULT_MODEL = resolve_model_ref(settings.get("YUNSHU_MODEL"))
MODELS_DIR = str(models_dir())

# Background tasks tracked for clean shutdown
_background_tasks: list[asyncio.Task] = []

# Startup timestamp for uptime tracking
_startup_time: float = 0.0


def _is_multi_model_enabled() -> bool:
    """True when YUNSHU_MULTI_MODEL is on."""
    return settings.get_bool("YUNSHU_MULTI_MODEL")


def _validate_settings() -> list[str]:
    """Parse every YUNSHU_* setting (raises SettingError on a bad value) and
    return warnings: unknown YUNSHU_* names and conflicting modes."""
    warnings = settings.validate(warn=False)
    if DEFAULT_MODEL and _is_multi_model_enabled():
        warnings.append(
            "Both YUNSHU_MODEL and YUNSHU_MULTI_MODEL are set — "
            "YUNSHU_MODEL takes precedence (single-model mode)"
        )
    return warnings


def _get_memory_limit_bytes() -> int:
    """Compute memory limit from YUNSHU_MAX_MEMORY_GB, or 80% of UMA."""
    limit_gb = settings.get("YUNSHU_MAX_MEMORY_GB")
    if limit_gb is not None:
        return int(limit_gb * 1024**3)  # 0 = 'disabled' (unlimited)

    # Default: 80% of UMA (reserve for system + KV cache)
    try:
        import subprocess

        result = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        uma = int(result.stdout.strip())
        return int(uma * 0.8)
    except Exception:
        logger.debug("failed to read sysctl hw.memsize", exc_info=True)
        return 0  # unlimited


def describe_load_error(model: str, exc: BaseException) -> str:
    """One readable line saying why ``model`` did not load."""
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    name = type(exc).__name__
    lowered = f"{name} {text}".lower()
    if (
        isinstance(exc, FileNotFoundError)
        or "no such file" in lowered
        or (model.startswith(("/", ".", "~")) and not Path(model).expanduser().exists())
    ):
        return (
            f"{model}: model path not found; check the path, list local models "
            "with `yunshu model list`, or download it with `yunshu pull`"
        )
    elif (
        "out of memory" in lowered
        or "insufficient memory" in lowered
        or (isinstance(exc, MemoryError))
    ):
        hint = "not enough memory for this model; use a smaller or more quantized one"
    elif "safetensors" in lowered or "header" in lowered or "truncated" in lowered:
        hint = "weights are damaged or incomplete; run `yunshu pull` again"
    elif isinstance(exc, ModelLoadError):
        return f"{model}: {text[:400]}"  # a refusal already says why; no traceback to look for
    else:
        hint = "see the server log for the traceback"
    return f"{model}: {name}: {text[:300]} ({hint})"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup/shutdown lifecycle with production hardening.

    Production features:
    - Startup validation of settings (bad values abort startup)
    - Startup timeout for model loading (configurable via YUNSHU_STARTUP_TIMEOUT)
    - Graceful shutdown: reject new -> drain -> cleanup -> model manager shutdown
    - Background task tracking for clean cancellation
    """
    global _background_tasks, _startup_time

    from .event_hub import close_streams_on_signals

    close_streams_on_signals()
    # Always reset state on lifespan entry — handles test isolation
    # where module-level globals persist between TestClient instances
    active.reset()
    _background_tasks = []

    # Store state on app for middleware to read (avoids stale module-level
    # state when TestClient doesn't trigger lifespan in Starlette 1.0+)
    registry = app.state.registry
    app.state.server_state = ServerState.RUNNING
    app.state.load_error = None

    from yunshu_engine import footprint_sampler

    footprint_sampler.start_from_settings()

    from . import tune_job

    await asyncio.to_thread(tune_job.sweep)

    from yunshu_engine import remote_code, template_limit

    remote_code.install()  # before any model loads, in every modality
    template_limit.install()

    from . import history as _history

    _history.start_from_settings()

    # ── Startup validation ──
    env_warnings = _validate_settings()
    for w in env_warnings:
        logger.warning("CONFIG: %s", w)

    # Validate model path exists in single-model mode
    if DEFAULT_MODEL:
        from pathlib import Path as _P

        model_path = _P(DEFAULT_MODEL)
        if not model_path.exists() and not DEFAULT_MODEL.startswith(
            ("hf://", "mlx-community/", "Qwen")
        ):
            logger.warning(
                "CONFIG: Model path '%s' does not exist locally and doesn't look like a HuggingFace ID — "
                "model loading may fail",
                DEFAULT_MODEL,
            )

    # ── Startup timeout ──
    startup_timeout = settings.get("YUNSHU_STARTUP_TIMEOUT")

    _startup_time = time.monotonic()
    app.state.startup_time = _startup_time

    if DEFAULT_MODEL:
        # Single-model mode. Pick the engine by model type: text-only mlx-lm
        # checkpoints and VLM/omni checkpoints (e.g. gemma-4-e4b vision, NVIDIA
        # Nemotron-Omni) are both served by Engine (mlx_vlm loader, round driver).
        # The chat/completions routers serve every engine through that one path. Native-speech realtime keeps its own OmniEngine (omni.py).
        _engine_mt = None
        try:
            from yunshu_engine.model_discovery import model_type_of

            _engine_mt = model_type_of(DEFAULT_MODEL)
        except Exception:
            logger.debug(
                "model-type detection failed; defaulting to LLM", exc_info=True
            )

        _engine_name = _engine_mt.name if _engine_mt is not None else "LLM"
        # Build the right engine for ANY modality via the shared map (the same path
        # multi-model loading uses), so `serve -m <model>` works for text, VLM, image,
        # video, TTS, ASR, OCR, and embedding/reranker models alike — not just the few
        # types previously special-cased (everything else fell to the text engine and
        # hard-failed "model type … not supported"). instantiate_engine also starts it.
        from yunshu_engine.model_manager import instantiate_engine

        logger.info("Single-model mode: %s detected as %s", DEFAULT_MODEL, _engine_name)
        try:
            from yunshu_engine.sampling_defaults import log_line

            from .sampling_defaults import model_path_for

            _sl = log_line(model_path_for(registry, DEFAULT_MODEL))
            if _sl:
                logger.info("%s", _sl)
        except Exception:
            logger.debug("sampling defaults log skipped", exc_info=True)
        try:
            from yunshu_engine.memory_ledger import Kind, get_ledger

            _ledger = get_ledger()
            _active_before = _ledger.active_bytes()
            engine = await asyncio.wait_for(
                instantiate_engine(_engine_mt, DEFAULT_MODEL),
                timeout=startup_timeout,
            )
            # the single-model server's weights, measured (no manager estimates them)
            engine.weights_lease = _ledger.reserve(
                f"model:{DEFAULT_MODEL}",
                Kind.WEIGHTS,
                max(0, _ledger.active_bytes() - _active_before),
            )
            # A Hugging Face cache snapshot is listed under its repo id.
            registry.set_engine(engine, display_id=hf_repo_id_for(DEFAULT_MODEL))
            logger.info(
                "Startup complete: model '%s' loaded (%.1fs)",
                DEFAULT_MODEL,
                time.monotonic() - _startup_time,
            )
        except TimeoutError:
            logger.error(
                "FATAL: model '%s' load timed out after %.0fs — server not ready",
                DEFAULT_MODEL,
                startup_timeout,
            )
            # No engine was bound (wait_for cancelled instantiate_engine), so
            # there is nothing to stop. Server starts; /health/ready reports
            # not-ready.
            app.state.load_error = (
                f"model load timed out after {startup_timeout:.0f}s "
                "(raise YUNSHU_STARTUP_TIMEOUT)"
            )
        except BaseException as e:
            if isinstance(e, asyncio.CancelledError | KeyboardInterrupt):
                raise
            app.state.load_error = describe_load_error(DEFAULT_MODEL, e)
            logger.error(
                "FATAL: model '%s' load failed: %s — server not ready",
                DEFAULT_MODEL,
                e,
                exc_info=True,  # the failing frame is what a bug report needs
            )

    elif _is_multi_model_enabled():
        # Multi-model mode: auto-discover and register models from models_dir.
        # init_model_manager(models_dir=...) already calls _discover_models()
        # internally — no second discovery pass needed here.
        max_bytes = _get_memory_limit_bytes()
        manager = registry.init_model_manager(
            max_memory_bytes=max_bytes if max_bytes > 0 else None,
            models_dir=MODELS_DIR,
        )

        pause_file.apply(manager)

        # One background loop: the ledger's eviction policy over the residency budget, then keep-alive / TTL.
        manager.ttl_seconds = settings.get("YUNSHU_MODEL_TTL_SECONDS")
        _background_tasks.append(asyncio.create_task(manager.sweep_loop(2.0)))
        if max_bytes > 0:
            logger.info(
                "Memory budget %.1fGB enforced by the ledger", max_bytes / 1024**3
            )

        logger.info(
            "Startup complete: multi-model mode, %d models registered (%.1fs)",
            len(manager.list_entries()),
            time.monotonic() - _startup_time,
        )

    # Initialize MCP client manager (LLM → external MCP tool servers)
    mcp_config_path = settings.get("YUNSHU_MCP_CONFIG")
    if mcp_config_path or settings.is_set("YUNSHU_MCP_SERVERS"):
        try:
            from yunshu_engine.mcp_client import init_mcp_client

            mcp_mgr = await init_mcp_client(config_path=mcp_config_path)
            if mcp_mgr and hasattr(app, "state"):
                app.state.mcp_client = mcp_mgr
            stats = mcp_mgr.get_stats()
            logger.info(
                "MCP client manager initialized: %d servers, %d tools",
                stats["connected_servers"],
                stats["total_tools"],
            )
        except Exception:
            logger.warning("MCP client initialization failed", exc_info=True)

    # Preload + warm the native-omni model so the first voice request is warm
    # (~4s) instead of cold (~30s). Opt out with YUNSHU_OMNI_PRELOAD=0.
    try:
        from .routers.omni import preload_and_warmup

        await preload_and_warmup(registry)
    except Exception:
        logger.warning("Omni preload hook failed", exc_info=True)

    try:
        from .routers import batches as _batches

        _batches.start_runner(app)  # resume unfinished Batch API jobs
    except Exception:
        logger.warning("Batch runner resume failed", exc_info=True)

    from . import evals_runner

    evals_runner.recover()
    from yunshu_engine.telemetry import sampler as host_sampler

    from . import job_leases

    app.state.job_leases = leases = job_leases.build(registry.model_manager)
    _background_tasks.append(leases.start())

    host_sampler.start()
    try:
        yield
    finally:
        await asyncio.to_thread(leases.stop)
        await asyncio.to_thread(host_sampler.stop)

    from . import downloads, tune_job

    await asyncio.to_thread(tune_job.shutdown)
    downloads.shutdown()
    await evals_runner.stop()
    try:
        await _batches.stop_runner()
    except Exception:
        logger.debug("Batch runner stop failed", exc_info=True)

    tavily_service = getattr(app.state, "tavily_service", None)
    if tavily_service is not None:
        try:
            await asyncio.wait_for(tavily_service.close(), 5)
        except Exception:
            logger.warning("Tavily service close failed", exc_info=True)

    # ═══ Graceful shutdown ═══
    logger.info(
        "Shutdown initiated: %d active requests, draining...",
        active.count,
    )
    app.state.server_state = ServerState.REQUESTED

    # Wait for active requests to drain by polling the LIVE counter: a one-shot
    # asyncio.Event stays set once the count has touched 0 at any point, so waiting on it
    # returned immediately with a request in flight and engine.stop() tore the model out
    # from under a running generation. Loop until the count is 0 or the timeout elapses.
    stop_budget.begin()  # already begun when a signal started this stop
    drain_timeout = stop_budget.drain_left()
    _drain_deadline = time.monotonic() + drain_timeout
    while active.count > 0 and time.monotonic() < _drain_deadline:
        await asyncio.sleep(0.1)
    if active.count > 0:
        logger.warning(
            "Shutdown drain timed out after %.0fs: %d requests still active",
            drain_timeout,
            active.count,
        )

    from .realtime.webrtc import close_all

    await close_all()

    await _history.stop()

    # Cancel any remaining background tasks
    for task in _background_tasks:
        if not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
    _background_tasks.clear()

    app.state.server_state = ServerState.SHUTTING_DOWN

    # Reset active request counter (drain is complete or timed out)
    active.reset()

    # Stop single-engine mode — call stop() even if not fully loaded
    # to clean up partial state from a failed start()
    engine = registry.get_engine()
    if engine:
        try:
            await engine.stop()
        except Exception:
            logger.warning("Engine stop failed", exc_info=True)

    # Stop model manager — use proper shutdown() for ordered unload
    manager = registry.model_manager
    if manager:
        try:
            await manager.shutdown()
        except Exception:
            logger.warning("Model manager shutdown failed", exc_info=True)

    # External tool servers last: nothing they do may keep the caches above from being saved
    try:
        from yunshu_engine.mcp_client import get_mcp_client_manager

        mcp = get_mcp_client_manager()
        if mcp is not None:
            await asyncio.wait_for(mcp.disconnect_all(), 10)
    except Exception:
        logger.warning("MCP client shutdown failed", exc_info=True)

    stop_budget.reset()  # a later app or engine in this process has no stop under way
    logger.info(
        "Shutdown complete (%.1fs uptime)",
        time.monotonic() - _startup_time,
    )
    _startup_time = 0.0
    app.state.startup_time = 0.0


_YUNSHU_LOGGERS = (
    "yunshu",
    "yunshu_gateway",
    "yunshu_engine",
    "yunshu_cli",
)


def uptime_seconds() -> float:
    """Seconds since startup (the monotonic clock minus the lifespan start)."""
    return time.monotonic() - _startup_time
