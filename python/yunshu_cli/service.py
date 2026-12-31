"""Yunshu CLI — service: run the server in the background at login (launchd).

``yunshu service install`` writes a per-user launchd agent
(``~/Library/LaunchAgents/com.yuhuanstudio.yunshu.plist``) that runs
``yunshu serve`` with the options given at install time, restarts it if it
crashes, and logs to ``~/Library/Logs/Yunshu/yunshu.log`` (rotated by size and age, archives
redacted). Nothing runs as
root and nothing outside those two paths is touched.
"""

from __future__ import annotations

import json
import os
import plistlib
import re
import subprocess
import sys
import time
from pathlib import Path

import typer
from rich.console import Console

from yunshu_common.launchd import parse_print
from yunshu_engine import paths, settings, stop_budget

from ._output import emit, fail, is_json
from .integrations.config_edit import ConfigError, replace_file

console = Console()
service_app = typer.Typer(
    help="Run Yunshu in the background at login (macOS launchd agent).",
    no_args_is_help=True,
)

_instance: str | None = None
_state_dir: Path | None = None


@service_app.callback()
def service_options(
    instance: str | None = typer.Option(
        None, "--instance", help="Isolated development launchd label (dev-*)."
    ),
    state_dir: Path | None = typer.Option(
        None,
        "--state-dir",
        help="External state/log directory for an isolated instance.",
    ),
):
    global _instance, _state_dir
    if bool(instance) != bool(state_dir):
        fail("--instance and --state-dir must be supplied together.", code=2)
    if instance and not re.fullmatch(r"dev-[a-z0-9-]{1,60}", instance):
        fail("Isolated instance must match dev-[a-z0-9-]{1,60}.", code=2)
    _instance, _state_dir = instance, state_dir.resolve() if state_dir else None


def _label() -> str:
    return paths.SERVICE_LABEL + ("." + _instance if _instance else "")


def _plist() -> Path:
    return (
        (_state_dir / (_label() + ".plist"))
        if _state_dir
        else paths.launch_agent_plist()
    )


# Passed through to the service when set in the installing shell, so the
# service finds the same Hugging Face cache and endpoint.
_PASSTHROUGH_ENV = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_ENDPOINT",
    "HF_HUB_OFFLINE",
    "YUNSHU_HOME",  # read from the environment only: the job must get it too
)
_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _target() -> str:
    return f"{_domain()}/{_label()}"


def log_file() -> Path:
    return (_state_dir if _state_dir else paths.log_dir()) / "yunshu.log"


def _console_label() -> str:
    return paths.CONSOLE_SERVICE_LABEL + ("." + _instance if _instance else "")


def _console_plist() -> Path:
    return (
        (_state_dir / (_console_label() + ".plist"))
        if _state_dir
        else paths.console_launch_agent_plist()
    )


def console_log_file() -> Path:
    return (_state_dir if _state_dir else paths.log_dir()) / "console.log"


def _console_target() -> str:
    return f"{_domain()}/{_console_label()}"


def _python() -> str:
    """The interpreter the plists name. A Homebrew one lives in a directory named after the
    version, which an upgrade removes; its ``opt`` link stays."""
    stable = re.sub(r"/Cellar/([^/]+)/[^/]+/", r"/opt/\1/", sys.executable)
    return stable if os.path.exists(stable) else sys.executable


def serve_args(
    model: str | None,
    models_dir: str | None,
    host: str,
    port: int,
    config: str | None,
    set_: list[str],
) -> list[str]:
    # The console is its own job (see console_args), so the engine never starts one itself.
    # -I keeps the working directory off sys.path: the job's WorkingDirectory is $HOME and
    # "python -m" puts the cwd first on sys.path, where a stray module shadows the venv's
    # (splash 344c0999's class).
    args = [
        _python(),
        "-I",
        "-m",
        "yunshu_cli",
        "serve",
        "--host",
        host,
        "--no-console",
    ]
    args += ["--port", str(port)]
    if model:
        p = Path(model).expanduser()
        args += ["--model", str(p.resolve()) if p.exists() else model]
    if models_dir:
        args += ["--models-dir", str(Path(models_dir).expanduser().resolve())]
    if config:
        args += ["--config", str(Path(config).expanduser().resolve())]
    for item in set_:
        args += ["--set", item]
    return args


def console_args(
    host: str, port: int, console_port: int, config: str | None
) -> list[str]:
    """The console job: it watches this engine over localhost and serves the web console."""
    engine_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    args = [
        _python(),
        "-I",  # keep the job's working directory off sys.path (splash 344c0999)
        "-m",
        "yunshu_console",
        "--engine",
        f"http://{engine_host}:{port}",
        "--host",
        host,
        "--port",
        str(console_port),
        "--log-level",
        "warning",
    ]
    if config:
        args += ["--config", str(Path(config).expanduser().resolve())]
    return args


def secret_set_items(set_: list[str]) -> list[str]:
    """The ``--set KEY=VALUE`` items that name a secret setting (token, keys): a plist is readable by other tools."""
    out = []
    for item in set_:
        name = settings._normalize_key(item.partition("=")[0])
        spec = settings.REGISTRY.get(name)
        if spec is not None and spec.secret:
            out.append(name)
    return out


def write_private(path: Path, data: bytes) -> None:
    """Write ``data`` readable by this user only (0600), whatever the umask or the file's old mode."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, data)
    finally:
        os.close(fd)


def ensure_console_token() -> Path | None:
    """Give the console a credential for a keyed engine, without the user copying a secret.

    The key file holds only hashes, so a new infer-scope key named ``console`` (what this Mac's browser and the
    console's agent are lent; the collector makes its own admin key) is created and its secret is written
    to a 0600 file beside the key file (never into a plist), which the console reads at start. Returns the file when
    one was written; None when the engine has no keys or the file's key still works."""
    from yunshu_common.keys import (
        KeyFileReader,
        console_token_path,
        default_path,
        read_console_token,
    )

    path = default_path()
    reader = KeyFileReader(path)
    if not reader.has_keys() or reader.locked:  # never write over a damaged key file
        return None
    existing = read_console_token(path)
    if existing and reader.is_valid(existing):
        return None
    from yunshu_gateway.security.key_store import KeyStore

    _, secret = KeyStore(path).create("console", scopes=["infer"])
    dest = console_token_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_private(dest, (secret + "\n").encode())
    return dest


# Never taken from the shell: each widens who can call the server or what a request can do on this Mac,
# so a variable left over in a developer's shell must not become a login item's setting. So is every
# `host_access` switch (trust_remote_code, local files, code execution, ...).
_NEVER_COPIED = frozenset(
    {
        "YUNSHU_AUTH_DISABLED",
        "YUNSHU_ADMIN_WRITE_EXEC_SETTINGS",
        "YUNSHU_AGENT_ROOTS",
        "YUNSHU_ALLOWED_HOSTS",
        "YUNSHU_CODE_EXECUTION_NETWORK_ALLOW",
        "YUNSHU_CODE_EXECUTION_ROOT",
        "YUNSHU_CONSOLE_HOST",
        "YUNSHU_CORS_ORIGINS",
        "YUNSHU_DEBUG_ROUTES",
        "YUNSHU_HOST",
        "YUNSHU_MCP_CONFIG",
        "YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE",
        "YUNSHU_MEDIA_DIR",
        "YUNSHU_MEDIA_INSECURE_SSL",
        "YUNSHU_TRUSTED_PROXIES",
        "YUNSHU_WEB_FETCH_ALLOW_PRIVATE",
    }
)


def shell_settings() -> tuple[dict[str, str], list[str]]:
    """``(settings to save, names left out)`` among the ``YUNSHU_*`` variables of the installing shell:
    launchd starts the service without them. Left out: secrets and the settings that lower protection.
    ``YUNSHU_CONFIG`` becomes ``--config``."""
    copied: dict[str, str] = {}
    refused: list[str] = []
    for name, spec in settings.REGISTRY.items():
        value = os.environ.get(name, "").strip()
        if not value or spec.secret or name == "YUNSHU_CONFIG":
            continue
        if name in _NEVER_COPIED or (spec.host_access and spec.type != "path"):
            refused.append(name)
            continue
        if spec.type == "path":
            p = Path(value).expanduser()
            if p.exists() or value.startswith("~"):  # otherwise a Hugging Face repo id
                value = str(p.resolve())
        copied[name] = value
    return copied, refused


def shell_only_secrets(in_file: dict[str, str]) -> list[str]:
    """Secret settings this shell has and the service will not."""
    return [
        name
        for name, spec in settings.REGISTRY.items()
        if spec.secret and os.environ.get(name, "").strip() and name not in in_file
    ]


def read_config(path: Path) -> dict[str, str]:
    """The settings in a config file (empty when there is none); a broken file is a usage error."""
    try:
        return dict(settings.load_config_file(path)) if path.is_file() else {}
    except (OSError, ValueError) as exc:  # TOMLDecodeError is a ValueError
        fail(f"Cannot read {path}: {exc}. Fix the file, then try again.", code=2)


def config_with(path: Path, values: dict[str, str]) -> str:
    """The config file's text with ``values`` added at the end; what was there stays byte for byte."""
    old = path.read_text() if path.is_file() else ""
    lines = [f"{k} = {json.dumps(v)}" for k, v in sorted(values.items())]
    head = old.rstrip("\n") + "\n" if old.strip() else ""
    return (
        head
        + "# Added by `yunshu service install` from the shell\n"
        + "\n".join(lines)
        + "\n"
    )


def launch_env() -> dict[str, str]:
    """The environment launchd gives the installed server beside its own HOME, USER and TMPDIR. The verification tool starts its servers from the
    same (``yunshu_verify.target.Server``), so a measured server computes like the installed one."""
    env = {"PATH": _PATH}
    env.update({k: os.environ[k] for k in _PASSTHROUGH_ENV if os.environ.get(k)})
    return env


def build_plist(
    program: list[str],
    *,
    label: str | None = None,
    log_path: Path | None = None,
    keep_alive_always: bool = False,
) -> dict:
    env = launch_env()
    if _instance:
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    log = str(log_path or log_file())
    return {
        "Label": label or _label(),
        "ProgramArguments": program,
        "RunAtLoad": True,
        # The engine restarts after a crash, not after a clean stop; the console whenever it ends.
        "KeepAlive": True if keep_alive_always else {"SuccessfulExit": False},
        "ThrottleInterval": 10,
        # Longer than the whole bounded stop (drain, cache writes) so launchd does not cut it.
        "ExitTimeOut": stop_budget.exit_timeout_seconds(),
        "WorkingDirectory": str(Path.home()),
        "EnvironmentVariables": env,
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }


def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True)


def _loaded() -> bool:
    return _launchctl("print", _target()).returncode == 0


def _console_loaded() -> bool:
    return _launchctl("print", _console_target()).returncode == 0


def _bootout(target: str) -> None:
    """Unload a job and wait until launchd has forgotten it. ``bootout`` returns while the engine is still draining, and a
    ``bootstrap`` of the same label in that window fails, so an upgrade over a busy service would end with no service."""
    _launchctl("bootout", target)
    bound = stop_budget.exit_timeout_seconds()
    deadline = time.monotonic() + bound
    while _launchctl("print", target).returncode == 0:
        if time.monotonic() >= deadline:
            fail(
                f"{target} is still loaded {bound} s after bootout; nothing else was changed. "
                "Look at `yunshu service status` and try again."
            )
        time.sleep(0.5)


def _wait_until_up(url: str, seconds: float) -> tuple[bool, str | None]:
    """Watch a just-started engine: ``(healthy, exit code if it died)``."""
    deadline = time.monotonic() + seconds
    while True:
        if _healthy(url):
            return True, None
        r = _launchctl("print", _target())
        code = parse_print(r.stdout).get("last_exit_code") if not r.returncode else None
        if code and code not in ("0", "(never exited)"):
            return False, code
        if time.monotonic() >= deadline:
            return False, None
        time.sleep(1.0)


def _log_tail(lines: int = 15) -> str:
    from yunshu_engine.log_rotation import redact

    try:
        with open(log_file(), "rb") as f:
            f.seek(max(0, f.seek(0, os.SEEK_END) - 16384))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return redact("\n".join(text.splitlines()[-lines:]))


def _installed_console_address(plist_path: Path) -> tuple[str, int] | None:
    try:
        args = plistlib.loads(plist_path.read_bytes())["ProgramArguments"]
        host = args[args.index("--host") + 1]
        port = int(args[args.index("--port") + 1])
    except (OSError, KeyError, ValueError, IndexError, plistlib.InvalidFileException):
        return None
    return ("127.0.0.1" if host == "0.0.0.0" else host), port


def _installed_address(plist_path: Path) -> tuple[str, int] | None:
    try:
        args = plistlib.loads(plist_path.read_bytes())["ProgramArguments"]
        host = args[args.index("--host") + 1]
        port = int(args[args.index("--port") + 1])
    except (OSError, KeyError, ValueError, IndexError, plistlib.InvalidFileException):
        return None
    return ("127.0.0.1" if host == "0.0.0.0" else host), port


@service_app.command("install")
def install(
    model: str | None = typer.Option(
        None,
        "--model",
        "-m",
        help="Model path or Hugging Face repo id to serve. Default: every model in the models directory.",
    ),
    models_dir: str | None = typer.Option(
        None, "--models-dir", "-d", help="Serve every model in this directory."
    ),
    host: str | None = typer.Option(
        None,
        "--host",
        help="Bind host. Default: YUNSHU_HOST of the settings file, else 127.0.0.1.",
    ),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
    config: str | None = typer.Option(
        None, "--config", "-c", help="TOML settings file the service reads."
    ),
    set_: list[str] = typer.Option(
        [], "--set", help="Setting override KEY=VALUE (repeatable)."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Print the launchd agent and change nothing."
    ),
    no_start: bool = typer.Option(
        False, "--no-start", help="Write the agent but do not start it now."
    ),
    force: bool = typer.Option(False, "--force", help="Replace an installed agent."),
    no_console: bool = typer.Option(
        False,
        "--no-console",
        help="Install the engine only: no console job (web console, docs, history).",
    ),
    console_port: int = typer.Option(
        8100, "--console-port", help="Port of the console job (YUNSHU_CONSOLE_PORT)."
    ),
    allow_unauthenticated: bool = typer.Option(
        False,
        "--allow-unauthenticated",
        help="Serve beyond this Mac (a non-loopback --host) with no auth token and no API keys.",
    ),
    wait: float = typer.Option(
        60.0,
        "--wait",
        min=0,
        help="Seconds to wait for the started engine to answer before returning.",
    ),
):
    """Install the launchd agents: the engine and, as its own job, the console; both start at login
    and restart on a crash. The console keeps serving and recording while the engine restarts."""
    if sys.platform != "darwin":
        fail("`yunshu service` uses launchd and runs on macOS only.", code=2)
    if _instance and not 18990 <= port <= 18999:
        fail("Isolated services use development ports 18990–18999 only.", code=2)
    if _instance and not no_console and not 18990 <= console_port <= 18999:
        fail(
            "An isolated service needs its own console port: --console-port 18990–18999, "
            "or --no-console.",
            code=2,
        )
    if config and not Path(config).expanduser().is_file():
        fail(f"Config file not found: {config}", code=2)
    try:
        config = config or settings.get("YUNSHU_CONFIG") or None
    except settings.ConfigFileError as exc:
        fail(str(exc), code=2)

    secrets_set = secret_set_items(set_)
    if secrets_set:
        fail(
            f"--set cannot carry {', '.join(secrets_set)}: the value would be written into the LaunchAgent plist. "
            f"Save it in the 0600 user config file instead (`yunshu config set {secrets_set[0]} <value>`, or a "
            "file of your own passed with --config).",
            code=2,
        )
    # The service reads the config file, not this shell: what the shell sets and the file does not is
    # saved there, where `yunshu config set` and the console can still change it. An isolated instance
    # never writes the user's file.
    config_path = Path(config).expanduser() if config else settings.user_config_path()
    in_file = read_config(config_path)
    shell, refused = shell_settings()
    given = {settings._normalize_key(item.partition("=")[0]) for item in set_}
    added = {
        k: v
        for k, v in shell.items()
        if k not in in_file and k not in given and not _instance
    }
    differs = sorted(k for k, v in shell.items() if k in in_file and in_file[k] != v)

    # Whatever the server would refuse to start with is checked here: under launchd a refusal is a
    # silent crash loop.
    values = {**in_file, **added}
    for item in set_:
        key, _, value = item.partition("=")
        values[settings._normalize_key(key)] = value
    host = host or values.get("YUNSHU_HOST") or "127.0.0.1"
    on = ("1", "true", "yes", "on")
    served = model or values.get("YUNSHU_MODEL")
    if served:
        from .doctor import check_model

        bad = [c for c in check_model(served, {}) if c.status == "fail"]
        if bad:
            fail(f"{bad[0].detail}. {bad[0].fix}", code=2)
    from yunshu_common.keys import KeyFileReader, default_path

    from .serve import _check_bind_address, exposed_without_auth

    shell_only = shell_only_secrets(values)
    if (
        not allow_unauthenticated
        and not values.get("YUNSHU_UDS")
        and exposed_without_auth(
            host,
            values.get("YUNSHU_AUTH_TOKEN"),
            KeyFileReader(default_path()).has_keys(),
            values.get("YUNSHU_AUTH_DISABLED", "").lower() in on,
        )
    ):
        note = (
            " (YUNSHU_AUTH_TOKEN is set in this shell only; the service would not see it.)"
            if "YUNSHU_AUTH_TOKEN" in shell_only
            else ""
        )
        fail(
            f"Refusing to install a service on {host} without authentication: anyone who can reach "
            "the port could use the model. Save a token with `yunshu config set YUNSHU_AUTH_TOKEN "
            "<token>` or create an API key in the console; to serve open on purpose, add "
            f"--allow-unauthenticated; to serve this Mac only, drop --host.{note}",
            code=2,
        )
    if not is_json():
        for name in shell_only:
            console.print(
                f"[yellow]Warning:[/] {name} is set in this shell only, and the service will not "
                f"have it. Save it with `yunshu config set {name} <value>`."
            )
        for name in refused:
            if name not in given and name not in in_file:
                console.print(
                    f"[yellow]Not copied:[/] {name} lowers protection. To run the service with it, "
                    f"pass --set {name}=<value>."
                )
        for name in differs:
            console.print(
                f"[yellow]Not copied:[/] {name} differs from the value in {config_path}, which the "
                "service keeps."
            )
        if _instance and shell:
            console.print(
                f"[yellow]Not copied:[/] {', '.join(sorted(shell))} (an isolated instance takes --set)."
            )
        if added:
            verb = "Would add" if dry_run else "Adding"
            console.print(
                f"{verb} to {config_path} from this shell: {', '.join(sorted(added))}",
                markup=False,
                soft_wrap=True,
            )
    args = serve_args(model, models_dir, host, port, config, set_)
    if allow_unauthenticated:
        args.append("--allow-unauthenticated")
    plist = build_plist(args)
    dest = _plist()
    console_plist = build_plist(
        console_args(host, port, console_port, config),
        label=_console_label(),
        log_path=console_log_file(),
        keep_alive_always=True,
    )
    if _state_dir:  # its own history file, not the one the main console records into
        console_plist["EnvironmentVariables"]["YUNSHU_CONSOLE_DB"] = str(
            _state_dir / "console-history.sqlite"
        )
    console_dest = _console_plist()
    if dry_run:
        text = plistlib.dumps(plist).decode()
        out: dict = {"path": str(dest), "plist": plist}
        if not no_console:
            out["console"] = {"path": str(console_dest), "plist": console_plist}
            text += "\n" + plistlib.dumps(console_plist).decode()
        emit(out, human=lambda: print(text))
        return
    if dest.exists() and not force:
        fail(
            f"Already installed at {dest}. Use --force to replace it, or "
            "`yunshu service uninstall` first.",
            code=1,
        )
    running = dest.exists() and _loaded()
    console_running = console_dest.exists() and _console_loaded()
    if not no_start:
        wanted = [] if running else [port]
        if not (no_console or console_running):
            wanted.append(console_port)
        for p in wanted:
            try:
                _check_bind_address(host, p)
            except OSError as exc:
                fail(
                    f"Cannot listen on {host}:{p}: {exc}. Stop what is using it (a `yunshu serve` "
                    "you started yourself?) or choose another port.",
                    code=2,
                )
    if running:
        _bootout(_target())
    if console_running:
        _bootout(_console_target())
    dest.parent.mkdir(parents=True, exist_ok=True)
    log_file().parent.mkdir(parents=True, exist_ok=True)
    if added:
        try:
            replace_file(config_path, config_with(config_path, added), private=True)
        except ConfigError as exc:
            fail(f"Nothing was installed: {exc}.", code=1)
    token_file = None if no_console or _instance else ensure_console_token()
    if token_file and not is_json():
        console.print(f"Console credential written to {token_file} (0600).")
    write_private(dest, plistlib.dumps(plist))
    if not no_console:
        write_private(console_dest, plistlib.dumps(console_plist))
    elif console_dest.exists():
        console_dest.unlink()
    started = False
    if not no_start:
        # The console first: it is happy to wait for an engine that is still loading its model.
        jobs = ([] if no_console else [console_dest]) + [dest]
        for job in jobs:
            r = _launchctl("bootstrap", _domain(), str(job))
            if r.returncode != 0:
                fail(
                    f"Wrote {job} but launchctl could not start it: {r.stderr.strip()}"
                )
        started = True
    shown = "127.0.0.1" if host == "0.0.0.0" else host
    healthy = False
    if started:
        healthy, died = _wait_until_up(f"http://{shown}:{port}", wait)
        if died:
            fail(
                f"Installed {dest}, but the engine does not stay up (exit code {died}); launchd "
                "keeps restarting it. `yunshu service uninstall` removes it. Last lines of "
                f"{log_file()}:\n{_log_tail()}",
                code=1,
                path=str(dest),
                log=str(log_file()),
            )
    if healthy:
        state = "Started and answering; it"
    elif started:
        state = (
            f"Started, but not answering after {wait:g}s (still loading? "
            "`yunshu service logs -f`); it"
        )
    else:
        state = "It"
    emit(
        {
            "path": str(dest),
            "log": str(log_file()),
            "started": started,
            "healthy": healthy,
            "config_added": sorted(added),
            "not_copied": sorted({*refused, *differs, *shell_only}),
            "console": None
            if no_console
            else {
                "path": str(console_dest),
                "log": str(console_log_file()),
                "url": f"http://{shown}:{console_port}/console/",
            },
        },
        human=lambda: console.print(
            f"[green]✓ Installed[/] {dest}\n"
            f"  {state} runs at login on "
            f"http://{host}:{port} and restarts after a crash.\n"
            f"  Logs: {log_file()}  (yunshu service logs -f)"
            + (
                ""
                if no_console
                else f"\n  Console (its own job, keeps recording while the engine restarts): "
                f"http://{shown}:{console_port}/console/\n  Logs: {console_log_file()}"
            )
        ),
    )


@service_app.command("uninstall")
def uninstall():
    """Stop the service and remove the launchd agent (models and logs are kept)."""
    dest = _plist()
    console_dest = _console_plist()
    if _console_loaded():
        _bootout(_console_target())
    if console_dest.exists():
        console_dest.unlink()
    was_loaded = _loaded()
    if was_loaded:
        _bootout(_target())
    removed = dest.exists()
    if removed:
        dest.unlink()
    emit(
        {"removed": removed, "stopped": was_loaded},
        human=lambda: console.print(
            f"[green]✓ Removed[/] {dest}" if removed else "Not installed."
        ),
    )


def outdated_agents() -> list[str]:
    """One warning for each installed definition (engine, console) that would cut a stop short."""
    return [
        why
        for dest in (_plist(), _console_plist())
        if (why := stop_budget.stale_exit_timeout(dest))
    ]


def renew(dest: Path) -> bool:
    """Bring a definition an older version wrote up to this one, with every option it was installed with.

    Two things age: the time a stop may take, and the interpreter, which a Homebrew upgrade removes with
    the old version's directory. True when the file changed (launchd reads it only when the job is loaded)."""
    try:
        plist = plistlib.loads(dest.read_bytes())
        program = plist["ProgramArguments"]
        gone = not os.path.exists(program[0])
    except (OSError, plistlib.InvalidFileException, KeyError, IndexError, TypeError):
        return False
    # another install's interpreter that still works is not ours to replace
    moved = program[0] != _python() and (gone or "/Cellar/" in program[0])
    if stop_budget.stale_exit_timeout(dest) is None and not moved:
        return False
    if moved:
        plist["ProgramArguments"] = [_python(), *program[1:]]
    plist["ExitTimeOut"] = max(
        plist.get("ExitTimeOut") or 0, stop_budget.exit_timeout_seconds()
    )
    write_private(dest, plistlib.dumps(plist))
    return True


def _done(key: str, text: str) -> None:
    stale = outdated_agents()

    def human() -> None:
        console.print(f"[green]✓ {text}[/]")
        for why in stale:
            console.print(f"[yellow]Outdated:[/] {why}")

    emit({key: True, **({"outdated": stale} if stale else {})}, human=human)


@service_app.command("start")
def start():
    """Start the installed service now."""
    dest = _plist()
    if not dest.exists():
        fail("Not installed. Run `yunshu service install --model <model>` first.")
    console_dest = _console_plist()
    if console_dest.exists() and not _console_loaded():
        renew(console_dest)
        _launchctl("bootstrap", _domain(), str(console_dest))
    if not _loaded():
        renew(dest)
    r = (
        _launchctl("kickstart", _target())
        if _loaded()
        else _launchctl("bootstrap", _domain(), str(dest))
    )
    if r.returncode != 0:
        fail(f"launchctl: {r.stderr.strip() or r.stdout.strip()}")
    _done("started", "Started")


@service_app.command("stop")
def stop():
    """Stop the service until the next login (or `yunshu service start`)."""
    if _console_loaded():
        _bootout(_console_target())
    if _loaded():
        _bootout(_target())
    emit({"stopped": True}, human=lambda: console.print("[green]✓ Stopped[/]"))


@service_app.command("restart")
def restart(
    engine_only: bool = typer.Option(
        False,
        "--engine-only",
        help="Leave the console job running (it records the restart as a gap).",
    ),
):
    """Restart the engine and the console, e.g. after an upgrade or after changing the config file."""
    if not _loaded():
        fail("The service is not running. Use `yunshu service start`.")
    jobs = [(_target(), _plist())]
    if not engine_only and _console_loaded():
        jobs.insert(0, (_console_target(), _console_plist()))
    for target, dest in jobs:
        if renew(dest):
            _bootout(target)
            r = _launchctl("bootstrap", _domain(), str(dest))
        else:
            r = _launchctl("kickstart", "-k", target)
        if r.returncode != 0:
            fail(f"launchctl: {r.stderr.strip()}")
    _done("restarted", "Restarted")


@service_app.command("status")
def status():
    """Installed? running? healthy? — and where the logs are."""
    dest = _plist()
    info: dict = {
        "installed": dest.exists(),
        "plist": str(dest),
        "log": str(log_file()),
    }
    r = _launchctl("print", _target())
    info["loaded"] = r.returncode == 0
    if info["loaded"]:
        info.update(parse_print(r.stdout))
    stale = outdated_agents()
    if stale:
        info["outdated"] = stale
    addr = _installed_address(dest) if dest.exists() else None
    if addr:
        info["url"] = f"http://{addr[0]}:{addr[1]}"
        info["healthy"] = _healthy(info["url"])
    console_dest = _console_plist()
    if console_dest.exists():
        cr = _launchctl("print", _console_target())
        c: dict = {
            "installed": True,
            "plist": str(console_dest),
            "log": str(console_log_file()),
            "loaded": cr.returncode == 0,
        }
        if c["loaded"]:
            c.update(parse_print(cr.stdout))
        caddr = _installed_console_address(console_dest)
        if caddr:
            c["url"] = f"http://{caddr[0]}:{caddr[1]}/console/"
        info["console"] = c
    if is_json():
        emit(info)
        return
    if not info["installed"]:
        console.print("Not installed. `yunshu service install --model <model>`")
        return
    state = (
        "running" if info.get("pid") else ("loaded" if info["loaded"] else "stopped")
    )
    console.print(
        f"Service: [bold]{state}[/]"
        + (f" (pid {info['pid']})" if info.get("pid") else "")
    )
    if "last_exit_code" in info:
        console.print(f"Last exit: {info['last_exit_code']}")
    if addr:
        mark = "[green]healthy[/]" if info["healthy"] else "[yellow]not answering[/]"
        console.print(f"Server: {info['url']} {mark}")
    console.print(f"Agent: {dest}\nLogs: {log_file()}")
    for why in stale:
        console.print(f"[yellow]Outdated:[/] {why}")
    c = info.get("console")
    if c:
        cstate = "running" if c.get("pid") else ("loaded" if c["loaded"] else "stopped")
        console.print(
            f"Console: [bold]{cstate}[/]"
            + (f" (pid {c['pid']})" if c.get("pid") else "")
            + (f" {c['url']}" if c.get("url") else "")
        )


def _healthy(url: str) -> bool:
    try:
        import httpx

        from ._client import http_kwargs

        return (
            httpx.get(
                f"{url}/health",
                timeout=2,
                headers={"X-Yunshu-Internal": "1"},
                **http_kwargs(url),
            ).status_code
            == 200
        )
    except Exception:  # noqa: BLE001
        return False


@service_app.command("logs")
def logs(
    lines: int = typer.Option(50, "--lines", "-n", min=1, help="Lines to show."),
    follow: bool = typer.Option(False, "--follow", "-f", help="Keep printing."),
    console_log: bool = typer.Option(
        False, "--console", help="Show the console job's log instead of the engine's."
    ),
):
    """Show the service log."""
    path = console_log_file() if console_log else log_file()
    if not path.exists():
        fail(f"No log yet at {path}.")
    cmd = ["tail", "-n", str(lines)] + (["-F"] if follow else []) + [str(path)]
    if follow and is_json():
        fail("--json logs is a snapshot; omit --follow or omit --json.", code=2)
    if follow:
        os.execvp("tail", cmd)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        fail(f"Cannot read {path}: {result.stderr.strip()}. Check log permissions.")
    emit(
        {"path": str(path), "lines": result.stdout.splitlines()},
        human=lambda: typer.echo(result.stdout, nl=False),
    )


@service_app.command("rotate-logs")
def rotate_logs():
    """Rotate the service log now (size / age limits: the log settings, see yunshu config).

    The running service does this by itself; this is for a stopped service or a manual
    check. Rotated files are gzip archives with tokens and API keys redacted.
    """
    from yunshu_engine import log_rotation

    result = log_rotation.rotate(log_file())
    emit(
        result,
        human=lambda: console.print(
            f"[green]✓ Rotated[/] to {result['archive']}"
            if result["rotated"]
            else "Nothing to rotate yet."
        ),
    )
