# Upstream (inspired): vllm-project/vllm (Apache-2.0) vllm/entrypoints/launchers/launcher.py shutdown modes @ 68088ed
"""Yunshu CLI — serve subcommand.

Starts the inference server in single-model or multi-model mode.
"""

from __future__ import annotations

import os
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from yunshu_engine import paths, settings

console = Console()

serve_app = typer.Typer(
    help="Start inference server.",
    no_args_is_help=False,
    context_settings={"allow_interspersed_args": True},
)


MIN_TOKEN_CHARS = 16
_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def expand_auto_token(value: str | None) -> tuple[str | None, bool]:
    """``--auth-token auto`` becomes a fresh random token (the caller prints it once)."""
    if value is not None and value.strip().lower() == "auto":
        import secrets

        return secrets.token_urlsafe(32), True
    return value, False


def exposed_without_auth(
    host: str, token: str | None, has_managed_keys: bool, auth_disabled: bool = False
) -> bool:
    """True when the bind address reaches beyond this Mac and nothing authenticates a caller."""
    return host not in _LOOPBACK_HOSTS and (
        auth_disabled or not (token or has_managed_keys)
    )


def auth_startup_warnings(host: str, token: str | None) -> list[str]:
    """Warnings for a weak credential at startup."""
    out: list[str] = []
    if token and len(token) < MIN_TOKEN_CHARS:
        out.append(
            f"the auth token is only {len(token)} characters; use at least "
            f"{MIN_TOKEN_CHARS} (`--auth-token auto` generates one)."
        )
    return out


def _is_omni_model(model: str | None) -> bool:
    """Best-effort: does this model have a Talker (native speech-to-speech)?

    Reads a local ``config.json`` when present (a Qwen3-Omni model carries a
    ``talker_config``); otherwise falls back to the model name. Used only to
    decide whether to auto-enable the voice path — never fatal.
    """
    if not model:
        return False
    cfg = os.path.join(model, "config.json")
    if os.path.isfile(cfg):
        try:
            import json

            with open(cfg) as f:
                c = json.load(f)
            if "talker_config" in c:
                return True
            return "omni" in str(c.get("model_type", "")).lower()
        except Exception:  # noqa: BLE001 - detection is best-effort
            pass
    return "omni" in model.lower()


_LIBRARY_ENV = frozenset(
    {
        "HF_ENDPOINT",
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "NO_PROXY",
        "no_proxy",
    }
)


def export_environment(env: dict[str, str]) -> None:
    """Put the settings overrides and the library variables (HF endpoint, proxies) into the process environment."""
    os.environ.update(
        {k: v for k, v in env.items() if k in _LIBRARY_ENV or k.startswith("YUNSHU_")}
    )


def _flag_overrides(
    *,
    model: str | None,
    models_dir: str | None,
    config: str | None,
    uds: str | None,
    set_: list[str],
    flags: dict[str, object],
) -> dict[str, object]:
    """The CLI flags and ``--set KEY=VALUE`` items as setting overrides (flags left unset are absent)."""
    from ._output import fail

    overrides: dict[str, object] = {}
    if config:
        overrides["YUNSHU_CONFIG"] = os.path.abspath(os.path.expanduser(config))
    for key, value in (
        ("YUNSHU_MODEL", model),
        ("YUNSHU_MODELS_DIR", models_dir),
        ("YUNSHU_MULTI_MODEL", True if models_dir else None),
        ("YUNSHU_UDS", os.path.abspath(os.path.expanduser(uds)) if uds else None),
        *flags.items(),
    ):
        if value is not None:
            overrides[key] = value
    for item in set_:
        key, sep, value = item.partition("=")
        name = settings._normalize_key(key)
        if not sep or name not in settings.REGISTRY:
            close = settings.close_matches(name)
            hint = f" (did you mean {', '.join(close)}?)" if close else ""
            fail(f"--set {item!r}: unknown setting{hint}", code=2)
        if name in settings.ENV_ONLY:
            fail(f"--set {item!r}: {settings.ENV_ONLY[name]}", code=2)
        overrides[name] = value
    return overrides


def _child_env(
    overrides: dict[str, object],
    host: str,
    http_proxy: str | None,
    https_proxy: str | None,
    no_proxy: str | None,
) -> dict[str, str]:
    """The environment of every process this command starts (worker / reload processes, the console):
    the current one plus the overrides as ``YUNSHU_*`` variables, the real bind address, the HF endpoint
    and the proxies."""
    env = os.environ.copy()
    env.update({k: settings._to_text(v) for k, v in overrides.items()})
    env["YUNSHU_HOST"] = host  # reload / worker processes see the real bind address too
    hf = settings.get("YUNSHU_HF_ENDPOINT")
    if hf:
        env["HF_ENDPOINT"] = hf
    for names, value in (
        (("HTTP_PROXY", "http_proxy"), http_proxy),
        (("HTTPS_PROXY", "https_proxy"), https_proxy),
        (("NO_PROXY", "no_proxy"), no_proxy),
    ):
        if value:
            env.update(dict.fromkeys(names, value))
    return env


@serve_app.callback(invoke_without_command=True)
def serve(
    model_ref: str | None = typer.Argument(
        None, help="Model path or Hugging Face ID (also accepted through --model/-m)."
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        "-m",
        help="Model path or HuggingFace ID (single-model mode). Without a model, every model in "
        "the models directory is served and loaded on its first request.",
    ),
    models_dir: str | None = typer.Option(
        None,
        "--models-dir",
        "-d",
        help="Directory to scan for models (multi-model mode).",
    ),
    host: str | None = typer.Option(
        None,
        "--host",
        "-h",
        help="Bind host (default 127.0.0.1; YUNSHU_HOST). 127.0.0.1 serves this Mac only; "
        "0.0.0.0 also serves the network (set --auth-token then).",
    ),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
    uds: str | None = typer.Option(
        None,
        "--uds",
        help="Serve on this Unix domain socket instead of TCP (same app; "
        "curl --unix-socket PATH http://localhost/v1/models). --host/--port are ignored.",
    ),
    workers: int = typer.Option(
        1,
        "--workers",
        "-w",
        help="Only 1: each worker would load its own copy of the model. Concurrent requests are "
        "batched inside the one process.",
    ),
    max_memory: str | None = typer.Option(
        None,
        "--max-memory",
        help="Max GPU memory for models (e.g., 32GB, 'disabled'). Default: 80% of system.",
    ),
    auth_token: str | None = typer.Option(
        None,
        "--auth-token",
        help="API bearer token for authentication. 'auto' generates a random one and prints it once.",
    ),
    mcp_config: str | None = typer.Option(
        None,
        "--mcp-config",
        help="Path to the MCP configuration file (JSON; `mcpServers` or `servers` key).",
    ),
    hf_endpoint: str | None = typer.Option(
        None,
        "--hf-endpoint",
        help="Custom HuggingFace Hub endpoint URL.",
    ),
    http_proxy: str | None = typer.Option(
        None,
        "--http-proxy",
        help="HTTP proxy URL.",
    ),
    https_proxy: str | None = typer.Option(
        None,
        "--https-proxy",
        help="HTTPS proxy URL.",
    ),
    no_proxy: str | None = typer.Option(
        None,
        "--no-proxy",
        help="Comma-separated hosts to bypass proxy.",
    ),
    log_level: str = typer.Option(
        "info", "--log-level", help="Log level (trace|debug|info|warning|error)."
    ),
    startup_timeout: float | None = typer.Option(
        None,
        "--startup-timeout",
        help="Max seconds to wait for model loading before giving up.",
    ),
    slow_request_threshold: float | None = typer.Option(
        None,
        "--slow-request-threshold",
        help="Log a warning for requests exceeding this duration (seconds).",
    ),
    drain_timeout: float | None = typer.Option(
        None,
        "--drain-timeout",
        help="Max seconds to wait for request draining on shutdown.",
    ),
    keep_alive_timeout: int | None = typer.Option(
        None,
        "--keep-alive-timeout",
        help="Seconds to keep idle connections alive (0 to disable).",
    ),
    max_request_size: int | None = typer.Option(
        None,
        "--max-request-size",
        help="Maximum request body size in bytes (default 32 MiB, the Anthropic Messages API limit).",
    ),
    server_header: bool = typer.Option(
        False,
        "--server-header",
        help="Include 'Server: Yunshu' header in responses (for reverse proxy compat).",
    ),
    allow_unauthenticated: bool = typer.Option(
        False,
        "--allow-unauthenticated",
        help="Serve beyond this Mac (a non-loopback --host) with no auth token and no API keys. "
        "Without it such a start is refused.",
    ),
    reload: bool = typer.Option(
        False,
        "--reload",
        help="Enable auto-reload (development mode).",
    ),
    no_console: bool = typer.Option(
        False,
        "--no-console",
        help="Do not start the console process (web console, docs, history) next to the engine.",
    ),
    console_port: int | None = typer.Option(
        None,
        "--console-port",
        help="Port of the console process (default 8100; YUNSHU_CONSOLE_PORT).",
    ),
    observe: bool = typer.Option(
        False,
        "--observe",
        help="Observe mode (YUNSHU_OBSERVE): debug routes, telemetry, serve log, audit "
        "log, token ids and generation capture on unless you set them yourself.",
    ),
    config: str | None = typer.Option(
        None,
        "--config",
        "-c",
        help="TOML file of YUNSHU_* settings (listed on the Configuration page of the documents in the console).",
    ),
    set_: list[str] = typer.Option(
        [],
        "--set",
        help="Override a setting: --set KEY=VALUE (repeatable; KEY with or "
        "without the YUNSHU_ prefix).",
    ),
):
    """Start Yunshu inference server."""
    import uvicorn

    from ._output import fail

    if model_ref and model and model_ref != model:
        fail(
            "The positional model and --model disagree. Use one model reference.",
            code=2,
        )
    model = model_ref or model
    if workers != 1:
        fail(
            f"--workers {workers} is not supported: every worker would load its own copy of the model "
            "and prefix cache. One server already batches concurrent requests.",
            code=2,
        )

    auth_token, _generated_token = expand_auto_token(auth_token)
    if _generated_token:
        console.print(
            f"[bold]Generated API token (shown once):[/] {auth_token}\n"
            "Clients send it as `Authorization: Bearer <token>`."
        )

    # Flags and --set become highest-precedence settings. They are also
    # exported so worker/reload subprocesses see them.
    overrides = _flag_overrides(
        model=model,
        models_dir=models_dir,
        config=config,
        uds=uds,
        set_=set_,
        flags=dict(
            YUNSHU_MAX_MEMORY_GB=max_memory,
            YUNSHU_AUTH_TOKEN=auth_token,
            YUNSHU_MCP_CONFIG=mcp_config,
            YUNSHU_HF_ENDPOINT=hf_endpoint,
            YUNSHU_STARTUP_TIMEOUT=startup_timeout,
            YUNSHU_SLOW_REQUEST_THRESHOLD=slow_request_threshold,
            YUNSHU_DRAIN_TIMEOUT=drain_timeout,
            YUNSHU_KEEP_ALIVE_TIMEOUT=keep_alive_timeout,
            YUNSHU_MAX_REQUEST_SIZE=max_request_size,
            YUNSHU_OBSERVE=True if observe else None,
            YUNSHU_CONSOLE=False if no_console else None,
            YUNSHU_CONSOLE_PORT=console_port,
        ),
    )
    for key, override in overrides.items():
        settings.set_override(key, override)
    try:
        for warning in settings.validate(warn=False):
            console.print(f"[yellow]Warning:[/] {warning}")
    except settings.SettingError as exc:
        fail(str(exc), code=2)
    host = host or settings.get("YUNSHU_HOST") or "127.0.0.1"
    settings.set_override(
        "YUNSHU_HOST", host
    )  # the Host check follows the real bind address

    if not uds and not settings.get("YUNSHU_UDS"):
        from yunshu_gateway.security import key_store

        if not allow_unauthenticated and exposed_without_auth(
            host,
            settings.get("YUNSHU_AUTH_TOKEN"),
            key_store.get_store().has_keys(),
            settings.get_bool("YUNSHU_AUTH_DISABLED"),
        ):
            fail(
                f"Refusing to serve on {host} without authentication: anyone who can reach this port "
                "could use the model. Set --auth-token (or --auth-token auto) or create an API key "
                "in the console; to serve open on purpose, add --allow-unauthenticated; "
                "to serve this Mac only, drop --host (127.0.0.1).",
                code=2,
            )

    # Fail before importing/loading a checkpoint when the chosen TCP endpoint
    # cannot bind. Uvicorn remains the authority at startup (another process
    # can acquire the port after this check). Unix sockets use their own path.
    if not uds and not settings.get("YUNSHU_UDS"):
        try:
            _check_bind_address(host, port)
        except OSError as exc:
            fail(
                f"Cannot listen on {host}:{port}: {exc}. "
                "Choose another --port (for example --port 8001), "
                "or stop the server already using this address.",
                code=2,
            )

    env = _child_env(overrides, host, http_proxy, https_proxy, no_proxy)

    effective_model = settings.get("YUNSHU_MODEL")
    effective_dir = settings.get("YUNSHU_MODELS_DIR")
    if not effective_model:
        # No model named: serve the models directory, each model loaded on its first request.
        settings.set_override("YUNSHU_MULTI_MODEL", True)
        env["YUNSHU_MULTI_MODEL"] = "1"
        effective_dir = effective_dir or str(paths.models_dir())
        _print_found_models(Path(effective_dir).expanduser())
    if effective_model:
        from yunshu_engine.model_discovery import resolve_model_ref

        # A name under the models directory, or a repo id already in the
        # Hugging Face cache, serves that local copy instead of downloading.
        local = resolve_model_ref(effective_model)
        assert local is not None  # an unmatched ref comes back unchanged
        if local != effective_model:
            console.print(f"[dim]Using the local copy of {effective_model}: {local}[/]")
            settings.set_override("YUNSHU_MODEL", local)
            env["YUNSHU_MODEL"] = local
            effective_model = local
        _preflight_model(effective_model)
    for warning in auth_startup_warnings(host, settings.get("YUNSHU_AUTH_TOKEN")):
        console.print(f"[yellow]Warning:[/] {warning}")
    is_multi = not effective_model

    # Native speech-to-speech is automatic: serving an omni model (one that has a
    # Talker) lights up the voice path by REUSING that same loaded model — no flag,
    # no second copy. Voice is off only for non-omni models or YUNSHU_REALTIME_OMNI=off.
    _omni_off = settings.get("YUNSHU_REALTIME_OMNI") in ("0", "false", "no", "off")
    voice_on = not _omni_off and (
        bool(settings.get("YUNSHU_OMNI_MODEL")) or _is_omni_model(effective_model)
    )

    # Display startup info
    _print_startup_banner(
        model=effective_model,
        models_dir=effective_dir,
        is_multi=is_multi,
        host=host,
        port=port,
        mcp_config=settings.get("YUNSHU_MCP_CONFIG"),
        hf_endpoint=settings.get("YUNSHU_HF_ENDPOINT"),
        has_proxy=bool(http_proxy or https_proxy),
        voice_on=voice_on,
    )

    if voice_on:
        console.print(
            "[dim]Native voice is on (same model serves text + speech). "
            "Run [bold]python examples/talk.py[/] to talk to it.[/]"
        )

    # Every YUNSHU_* override goes to os.environ as well as to the in-process overrides: reload / worker
    # processes import settings afresh, and so does every child this process starts without an explicit env
    # (the sandbox, PLE repack, workers), which must resolve the same directories and flags as the server.
    export_environment(env)

    # The console is its own light process: started next to the engine, never inside it.
    # If it dies the engine is unaffected; the service runs it as a separate job instead.
    if not uds and not settings.get("YUNSHU_UDS"):
        _start_console_sibling(host, port, env)

    uds_path = settings.get("YUNSHU_UDS")
    if uds_path:
        console.print(f"[bold]Unix socket:[/] {uds_path}")
        private_socket(uds_path)
    _rotate_service_log()
    from ._output import emit

    emit(
        {
            "event": "starting",
            "model": effective_model,
            "models_dir": effective_dir,
            "host": host,
            "port": port,
            "uds": uds_path,
            "health_url": f"http://{host}:{port}/health" if not uds_path else None,
        }
    )
    from yunshu_gateway import pause_file

    pause_file.use(uds_path or port)
    uvicorn.run(
        "yunshu_gateway.main:app",
        **({"uds": uds_path} if uds_path else {"host": host, "port": port}),
        log_level=log_level,
        reload=reload,
        factory=False,
        timeout_keep_alive=settings.get("YUNSHU_KEEP_ALIVE_TIMEOUT"),
        # Ctrl-C / SIGTERM: in-flight requests get this long to finish, then
        # their connections are cancelled (which stops their GPU work) and the
        # server exits. Without it uvicorn waits for open streams forever.
        timeout_graceful_shutdown=graceful_shutdown_timeout(
            settings.get("YUNSHU_DRAIN_TIMEOUT")
        ),
        # NB: uvicorn.run has no request-size limit kwarg; the limit is enforced
        # by the gateway middleware via YUNSHU_MAX_REQUEST_SIZE (set above).
        # uvicorn types server_header as bool; the name string is what the Server header carries
        server_header="Yunshu" if server_header else None,  # type: ignore[arg-type]
        # uvicorn closes a WebSocket frame over ws_max_size (default 16 MiB) with 1009
        # before the app sees it: keep it level with what HTTP accepts.
        ws_max_size=settings.get("YUNSHU_MAX_REQUEST_SIZE"),
    )


def private_socket(path: str) -> None:
    """Leave a socket file only its owner can open where uvicorn will listen.

    uvicorn gives a new socket the mode 0666, and keeps the mode of one that is there. A stale file of a crashed run is
    replaced; anything that is no socket is left alone, and uvicorn reports it."""
    import contextlib
    import socket
    import stat

    with contextlib.suppress(OSError):
        if stat.S_ISSOCK(os.stat(path).st_mode):
            os.unlink(path)
    with (
        contextlib.suppress(OSError),
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as placeholder,
    ):
        placeholder.bind(path)
        os.chmod(path, 0o600)


def graceful_shutdown_timeout(drain_timeout: float) -> int:
    """uvicorn's per-connection grace: 0 aborts in-flight requests at once (vLLM ``shutdown_timeout=0``
    is "abort", N is "drain N s"), never "wait forever" (``int(x) or None`` turned 0 and 0.5 into that)."""
    import math

    return max(0, math.ceil(float(drain_timeout)))


def _start_console_sibling(host: str, port: int, env: dict[str, str]) -> None:
    """Start ``yunshu console`` for this engine unless it is off or already running."""
    if not settings.get("YUNSHU_CONSOLE"):
        return
    import atexit
    import subprocess
    import sys

    from .console_cmd import console_port_busy

    cport = int(settings.get("YUNSHU_CONSOLE_PORT") or 8100)
    chost = settings.get("YUNSHU_CONSOLE_HOST") or host
    shown = "127.0.0.1" if chost in ("0.0.0.0", "") else chost
    if console_port_busy(chost, cport):
        console.print(
            f"[dim]A console is already running at http://{shown}:{cport}/console/ "
            "(for example the service's); it will find this engine on its own.[/]"
        )
        return
    engine = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}"
    args = [
        sys.executable,
        "-I",  # keep the inherited working directory off sys.path (splash 344c0999)
        "-m",
        "yunshu_console",
        "--engine",
        engine,
        "--host",
        chost,
        "--port",
        str(cport),
        "--log-level",
        "warning",
    ]
    try:
        child = subprocess.Popen(args, stdin=subprocess.DEVNULL, env=env)
    except OSError as exc:
        console.print(f"[yellow]Warning:[/] could not start the console process: {exc}")
        return

    def stop_child() -> None:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()

    atexit.register(stop_child)
    console.print(
        f"[bold]Console[/] http://{shown}:{cport}/console/  (its own process; --no-console to skip)"
    )


def _check_bind_address(host: str, port: int) -> None:
    """Check the actual bind address without contacting or stopping its owner."""
    import socket

    if not 0 <= port <= 65535:
        raise OSError("port must be between 0 and 65535")
    addresses = socket.getaddrinfo(
        host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
    )
    for family, socktype, proto, _, address in addresses:
        with socket.socket(family, socktype, proto) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(address)
    if not addresses:
        raise OSError("no usable bind address")


def _rotate_service_log() -> None:
    """Under the launchd agent (stdout is the service log) keep that log rotated."""
    from yunshu_engine import log_rotation, paths

    log = paths.log_dir() / "yunshu.log"
    if log_rotation.stdout_is(log):
        log_rotation.start_background(log)


def _preflight_model(model: str) -> None:
    """Say so before loading when the model cannot work (a path that does not
    exist, a half-finished download, weights larger than memory). The server
    still starts and ``/health/ready`` reports why it is not ready, so a
    supervisor (launchd, Docker) does not restart-loop and a client gets a
    503 with the reason."""
    from .doctor import check_model

    info: dict = {}
    try:
        import mlx.core as mx

        info = dict(mx.device_info())
    except Exception:  # noqa: BLE001 - doctor falls back to sysctl
        pass
    for c in check_model(model, info):
        if c.status == "fail":
            console.print(
                f"[red]Error:[/] {c.detail}\n  {c.fix}\n"
                "  The server starts anyway; /health/ready reports it as not ready."
            )
        if c.status == "warn":
            console.print(f"[yellow]Warning:[/] {c.detail}. {c.fix}")


def _print_found_models(directory: Path) -> None:
    """What a server started without a model will offer (the server's own discovery: the models
    directory and, unless turned off, the Hugging Face cache), or how to get a model."""
    from yunshu_engine.model_discovery import (
        discover_hf_cache_models,
        discover_models,
        weights_complete,
    )

    found = discover_models(directory) if directory.is_dir() else {}
    where = str(directory)
    if settings.get_bool("YUNSHU_HF_CACHE_MODELS"):
        found = discover_hf_cache_models(found)
        where += " and the Hugging Face cache"
    if not found:
        from yunshu_gateway.starters import recommended

        pick = recommended()
        example = pick["repo"] if pick else "mlx-community/Qwen3.5-0.8B-MLX-bf16"
        console.print(
            f"No model in {where} yet. Get one with `yunshu pull <org/name>` (for this Mac: "
            f"`yunshu pull {example}`), `yunshu setup`, or the console's Models page.",
            markup=False,
            soft_wrap=True,
        )
        return
    console.print(
        f"Serving {len(found)} model{'s' if len(found) > 1 else ''} from {where}, "
        "each loaded on its first request:",
        markup=False,
        soft_wrap=True,
    )
    for name, info in found.items():
        partial = (
            ""
            if weights_complete(Path(info.model_path))[0]
            else " (download incomplete)"
        )
        console.print(f"  {name}{partial}", markup=False)


def _print_startup_banner(
    model: str | None,
    models_dir: str | None,
    is_multi: bool,
    host: str,
    port: int,
    mcp_config: str | None = None,
    hf_endpoint: str | None = None,
    has_proxy: bool = False,
    voice_on: bool = False,
):
    """Print a rich startup banner."""
    console.print()

    table = Table(show_header=False, border_style="bright_blue", padding=(0, 2))
    table.add_column(style="bold cyan", width=20)
    table.add_column()

    from yunshu_engine.version import yunshu_version

    table.add_row("Yunshu", f"[bold green]{yunshu_version()}[/]")
    table.add_row("Mode", "Multi-model" if is_multi else "Single-model")
    if model:
        table.add_row("Model", model)
    if models_dir:
        table.add_row("Models Dir", models_dir)
    _uds = settings.get("YUNSHU_UDS")
    table.add_row("Address", f"unix:{_uds}" if _uds else f"http://{host}:{port}")
    if voice_on:
        table.add_row("Voice", "[bold green]native speech-to-speech (omni) ON[/]")

    if mcp_config:
        table.add_row("MCP Config", mcp_config)
    if hf_endpoint:
        table.add_row("HF Endpoint", hf_endpoint)
    if has_proxy:
        table.add_row("Proxy", "configured")

    table.add_row("Endpoints", "/v1/chat/completions, /v1/models, /health")

    console.print(
        Panel(table, title="[bold]Yunshu Server[/]", border_style="bright_blue")
    )
    console.print()
    from yunshu_gateway.local_operator import owner_rule

    console.print(owner_rule(), markup=False, highlight=False, soft_wrap=True)
