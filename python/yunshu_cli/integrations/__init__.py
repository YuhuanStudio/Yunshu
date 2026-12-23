from __future__ import annotations

"""Yunshu CLI — launch subcommand.

Launch external coding tools (Codex, OpenCode, Pi) configured
to use a running Yunshu server.
"""


import json
import logging
import os
import shlex
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from yunshu_engine import paths

from .._client import Gateway, GatewayError, http_kwargs
from .._output import auth_headers, client_key, fail, token_withheld
from .agent_config import (
    ModelInfo,
    claude_code_env,
    claude_statusline_settings,
    codex_catalog,
    codex_overrides,
    opencode_provider,
)
from .config_edit import ConfigError, parse_jsonc, replace_file, set_json_entry

console = Console()
# Options may follow the tool name (`yunshu launch codex --dry-run -m x`).
launch_app = typer.Typer(
    help="Launch external tools.",
    no_args_is_help=True,
    context_settings={"allow_interspersed_args": True},
)

logger = logging.getLogger(__name__)


# ── Integration Base ──


@dataclass
class Integration:
    name: str
    display_name: str
    install_check: str
    install_hint: str

    def is_installed(self) -> bool:
        return shutil.which(self.install_check) is not None

    def launch(self, base_url: str, api_key: str, model: str, **kwargs) -> None:
        """Start the tool against ``base_url`` (the server's address without ``/v1``)."""
        raise NotImplementedError

    def preview(self, base_url: str, api_key: str, info: ModelInfo, **kwargs) -> str:
        """What ``launch`` would write / export, as text (``--dry-run``)."""
        return ""


# ── Codex Integration ──


class CodexIntegration(Integration):
    """OpenAI Codex CLI — configured per launch with ``-c`` overrides: ``~/.codex`` is not touched."""

    def __init__(self):
        super().__init__(
            name="codex",
            display_name="Codex",
            install_check="codex",
            install_hint="npm install -g @openai/codex",
        )

    @staticmethod
    def catalog_path() -> Path:
        """Our own model catalog, in Yunshu's directory."""
        return paths.home() / "launch" / "codex-models.json"

    def command(self, base_url: str, info: ModelInfo) -> list[str]:
        args = ["codex"]
        for item in codex_overrides(info, base_url, str(self.catalog_path())):
            args += ["-c", item]
        return [*args, "-m", info.id]

    def preview(self, base_url: str, api_key: str, info: ModelInfo, **kwargs) -> str:
        return (
            f"{shlex.join(self.command(base_url, info))}\n# {self.catalog_path()}\n"
            + json.dumps(codex_catalog(info), indent=2)
        )

    def launch(self, base_url: str, api_key: str, model: str, **kwargs) -> None:
        info = kwargs.get("info") or ModelInfo(id=model)
        replace_file(
            self.catalog_path(), json.dumps(codex_catalog(info), indent=2) + "\n"
        )
        env = os.environ.copy()
        env["YUNSHU_API_KEY"] = api_key or "yunshu"
        console.print(f"[bold]Launching[/] Codex with model {model}...")
        os.execvpe("codex", self.command(base_url, info), env)


# ── Claude Code Integration ──


class ClaudeCodeIntegration(Integration):
    """Claude Code — environment only: nothing under ~/.claude is written."""

    def __init__(self):
        super().__init__(
            name="claude",
            display_name="Claude Code",
            install_check="claude",
            install_hint="npm install -g @anthropic-ai/claude-code",
        )

    def preview(self, base_url: str, api_key: str, info: ModelInfo, **kwargs) -> str:
        env = claude_code_env(info, base_url, api_key, kwargs.get("effort"))
        text = "\n".join(f"export {k}={v}" for k, v in env.items())
        if kwargs.get("statusline", True):
            cmd = _statusline_command(base_url)
            settings = claude_statusline_settings(
                cmd, _claude_user_settings(os.environ)
            )
            if settings:
                text += f"\n# claude --settings '{settings}'"
        return text

    def launch(self, base_url: str, api_key: str, model: str, **kwargs) -> None:
        info = kwargs.get("info") or ModelInfo(id=model)
        env = os.environ.copy()
        # A stray key or Bedrock / Vertex switch in the shell would send requests elsewhere.
        for k in (
            "ANTHROPIC_API_KEY",
            "CLAUDE_CODE_USE_BEDROCK",
            "CLAUDE_CODE_USE_VERTEX",
        ):
            env.pop(k, None)
        env.update(claude_code_env(info, base_url, api_key, kwargs.get("effort")))
        args = ["claude"]
        if kwargs.get("statusline", True):
            cmd = _statusline_command(base_url)
            settings = claude_statusline_settings(cmd, _claude_user_settings(env))
            if settings:
                if api_key:
                    env["YUNSHU_API_KEY"] = api_key
                args += ["--settings", settings]
        console.print(f"[bold]Launching[/] Claude Code with model {model}...")
        os.execvpe("claude", args, env)


def _statusline_command(url: str) -> str:
    """The shell command Claude Code runs for its status line."""
    exe = shutil.which("yunshu")
    prefix = shlex.quote(exe) if exe else f"{shlex.quote(sys.executable)} -m yunshu_cli"
    return f"{prefix} statusline --url {shlex.quote(url)}"


def _claude_user_settings(env: dict[str, str]) -> dict:
    """The user's and this project's Claude Code settings (read-only), to see whether they have their
    own status line."""
    base = Path(env.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    project = Path.cwd() / ".claude"
    merged: dict = {}
    for path in (
        base / "settings.json",
        project / "settings.json",
        project / "settings.local.json",
    ):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            merged.update(data)
    return merged


# ── OpenCode Integration ──


class OpenCodeIntegration(Integration):
    """OpenCode — configured per launch with ``OPENCODE_CONFIG_CONTENT``, which OpenCode merges over
    its config files: ``opencode.json`` is not touched."""

    def __init__(self):
        super().__init__(
            name="opencode",
            display_name="OpenCode",
            install_check="opencode",
            install_hint="curl -fsSL https://opencode.ai/install | bash",
        )

    @staticmethod
    def config(base_url: str, api_key: str, info: ModelInfo) -> dict:
        return {
            "provider": {"yunshu": opencode_provider(info, base_url, api_key)},
            "model": f"yunshu/{info.id}",
        }

    def preview(self, base_url: str, api_key: str, info: ModelInfo, **kwargs) -> str:
        cfg = self.config(base_url, api_key, info)
        return "# OPENCODE_CONFIG_CONTENT\n" + json.dumps(cfg, indent=2)

    def env(self, base_url: str, api_key: str, info: ModelInfo) -> dict[str, str]:
        env = os.environ.copy()
        cfg = self.config(base_url, api_key, info)
        if env.get("OPENCODE_CONFIG_CONTENT", "").strip():
            # The shell already passes inline config: ours goes on top of it.
            try:
                mine = parse_jsonc(env["OPENCODE_CONFIG_CONTENT"]).value
                providers = {**mine.get("provider", {}), **cfg["provider"]}
                cfg = {**mine, **cfg, "provider": providers}
            except (ValueError, TypeError, AttributeError) as exc:
                raise ConfigError(
                    f"OPENCODE_CONFIG_CONTENT in this shell is not a JSON object ({exc}); "
                    "unset it, then try again"
                ) from exc
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(cfg)
        return env

    def launch(self, base_url: str, api_key: str, model: str, **kwargs) -> None:
        info = kwargs.get("info") or ModelInfo(id=model)
        env = self.env(base_url, api_key, info)
        console.print(f"[bold]Launching[/] OpenCode with model {model}...")
        os.execvpe("opencode", ["opencode", "--model", f"yunshu/{info.id}"], env)


# ── Pi Integration ──


class PiIntegration(Integration):
    """Pi coding agent — adds the ``yunshu`` provider to ``~/.pi/agent/models.json``; the model is
    chosen with ``--model``, so Pi's own default provider and model stay as they were."""

    MODELS_PATH = Path.home() / ".pi" / "agent" / "models.json"

    def __init__(self):
        super().__init__(
            name="pi",
            display_name="Pi",
            install_check="pi",
            install_hint="npm install -g @earendil-works/pi-coding-agent",
        )

    @staticmethod
    def provider(base_url: str, api_key: str, info: ModelInfo) -> dict:
        return {
            "baseUrl": f"{base_url}/v1",
            "api": "openai-completions",
            "apiKey": api_key or "yunshu",
            "authHeader": True,
            "models": [
                {
                    "id": info.id,
                    "name": info.display_name or info.id,
                    # Without these Pi assumes a 128K window and compacts at the wrong point.
                    "contextWindow": info.context,
                    "maxTokens": info.max_output,
                    "reasoning": info.reasoning,
                    "input": ["text", "image"] if info.vision else ["text"],
                    "cost": {"input": 0, "output": 0},
                }
            ],
        }

    def preview(self, base_url: str, api_key: str, info: ModelInfo, **kwargs) -> str:
        entry = {"providers": {"yunshu": self.provider(base_url, api_key, info)}}
        return (
            f"# {self.MODELS_PATH} (only this entry is added or updated)\n"
            f"{json.dumps(entry, indent=2)}\n# pi --model yunshu/{info.id}"
        )

    def configure(self, base_url: str, api_key: str, info: ModelInfo) -> None:
        changed = set_json_entry(
            self.MODELS_PATH,
            ("providers", "yunshu"),
            self.provider(base_url, api_key, info),
            private=bool(api_key),
        )
        if changed:
            console.print(f"[green]✓[/] Config updated: {self.MODELS_PATH}")

    def launch(self, base_url: str, api_key: str, model: str, **kwargs) -> None:
        info = kwargs.get("info") or ModelInfo(id=model)
        self.configure(base_url, api_key, info)
        args = ["pi", "--model", f"yunshu/{info.id}"]
        console.print(f"[bold]Launching[/] Pi with model {model}...")
        os.execvpe("pi", args, os.environ.copy())


# ── Registry ──

INTEGRATIONS: dict[str, Integration] = {
    "claude": ClaudeCodeIntegration(),
    "codex": CodexIntegration(),
    "opencode": OpenCodeIntegration(),
    "pi": PiIntegration(),
}


def _fetch_info(url: str, model: str, api_key: str | None = None) -> ModelInfo:
    """The served model's facts (window, output limit, effort levels, vision, web search). A server with API keys
    answers /v1/models only with one, so ``--api-key`` is sent too; without the card the tool would run on
    defaults (a 131K window instead of the model's own), so that fallback is said out loud."""
    import httpx

    headers = {**auth_headers(url, api_key), "X-Yunshu-Internal": "1"}
    status = None
    try:
        resp = httpx.get(
            f"{url}/v1/models", headers=headers, timeout=5, **http_kwargs(url)
        )
        status = resp.status_code
        if resp.status_code == 200:
            for item in resp.json().get("data", []):
                if item.get("id") == model:
                    return ModelInfo.from_models_item(item)
    except Exception:
        logger.debug("failed to read the model card from the server", exc_info=True)
    hint = " (pass --api-key)" if status in (401, 403) else ""
    console.print(
        f"[yellow]Could not read the model card for {model} from {url}{hint}; "
        "using default limits (131072-token window).[/]"
    )
    return ModelInfo(id=model)


# ── Commands ──


@launch_app.command("list")
def list_tools():
    """List available tool integrations."""
    from .._output import emit, is_json

    if is_json():
        emit(
            {
                "integrations": [
                    {
                        "name": integ.display_name,
                        "installed": integ.is_installed(),
                        "install_hint": integ.install_hint,
                    }
                    for integ in INTEGRATIONS.values()
                ]
            }
        )
        return

    table = Table(title="Available Integrations")
    table.add_column("Tool", style="bold cyan")
    table.add_column("Status")
    table.add_column("Install")

    for integ in INTEGRATIONS.values():
        installed = integ.is_installed()
        table.add_row(
            integ.display_name,
            "[green]installed[/]" if installed else "[dim]not installed[/]",
            integ.install_hint if not installed else "—",
        )

    console.print(table)


@launch_app.callback(invoke_without_command=True)
def launch_tool(
    tool: str = typer.Argument(
        "list", help="Tool to launch: claude, codex, opencode, pi, or 'list'."
    ),
    model: str | None = typer.Option(None, "--model", "-m", help="Model to use."),
    url: str = typer.Option(
        "http://localhost:8000",
        "--url",
        "-u",
        envvar="YUNSHU_GATEWAY_URL",
        help="Server URL.",
    ),
    api_key: str | None = typer.Option(
        None,
        "--api-key",
        "-k",
        help="API key. Default: YUNSHU_API_KEY, then, for a server on this Mac, "
        "YUNSHU_AUTH_TOKEN.",
    ),
    effort: str | None = typer.Option(
        None, "--effort", help="Claude Code reasoning effort (low, medium, high, ...)."
    ),
    statusline: bool = typer.Option(
        True,
        "--statusline/--no-statusline",
        help="Claude Code: show live engine state (prefill progress, decode speed, cache hit) in its "
        "status line, unless you already have a status line of your own.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the configuration instead of writing it and launching the tool.",
    ),
):
    """Launch an external coding tool configured for Yunshu.

    The model's real context window, output limit, reasoning-effort levels and vision
    support are read from the server and handed to the tool, which would otherwise guess
    (Claude Code assumes 200K for an unknown model, Codex has no catalog entry for it).
    """
    if tool == "list":
        return list_tools()

    integration = INTEGRATIONS.get(tool)
    if not integration:
        console.print(f"[red]Unknown tool: {tool}[/]")
        console.print(f"Available: {', '.join(INTEGRATIONS.keys())}")
        raise typer.Exit(1)

    if not dry_run and not integration.is_installed():
        console.print(f"[red]{integration.display_name} is not installed.[/]")
        console.print(f"Install: [bold]{integration.install_hint}[/]")
        raise typer.Exit(1)

    # Check server
    from urllib.parse import urlsplit

    import httpx

    from .._client import check_url

    # The tool gets the address as given (scheme, IPv6 brackets, a reverse proxy's path), not one
    # rebuilt from host and port. Each tool adds /v1 itself.
    url = check_url(url).rstrip("/").removesuffix("/v1")
    if "@" in urlsplit(url).netloc:
        fail(
            "--url carries a user:password, which would end up in the tool's process arguments and "
            "config file. Remove it and pass the key with --api-key.",
            code=2,
        )
    if note := token_withheld(url, api_key):
        console.print(f"[yellow]{note}[/]")
    api_key = client_key(url, api_key)

    try:
        resp = httpx.get(
            f"{url}/health",
            headers={"X-Yunshu-Internal": "1"},
            timeout=5,
            **http_kwargs(url),
        )
        resp.raise_for_status()
    except httpx.ConnectError:
        from .._client import unreachable

        unreachable(url)
    except Exception as exc:  # noqa: BLE001
        logger.debug("health check failed for %s", url, exc_info=True)
        console.print(
            f"[red]The server at {url} is not healthy: {exc}.[/] Check it with `yunshu status` "
            "and `yunshu service logs`."
        )
        raise typer.Exit(1) from None

    # Resolve model
    resolved_model = model
    if not resolved_model:
        try:
            resolved_model = Gateway(url, api_key=api_key).resolve_model(internal=True)
        except GatewayError as exc:
            hint = (
                " Pass --api-key or export YUNSHU_API_KEY."
                if exc.status in (401, 403)
                else ""
            )
            fail(f"The server did not give its model list: {exc.detail}.{hint}")
    if not resolved_model:
        console.print("[red]No model available.[/]")
        raise typer.Exit(1)

    info = _fetch_info(url, resolved_model, api_key)
    if dry_run:
        console.print(
            integration.preview(
                url,
                "<your API key>" if api_key else "",  # never print the real one
                info,
                effort=effort,
                statusline=statusline,
            ),
            markup=False,
        )
        return
    try:
        integration.launch(
            url,
            api_key,
            resolved_model,
            info=info,
            effort=effort,
            statusline=statusline,
        )
    except ConfigError as exc:
        fail(f"Nothing was changed: {exc}.")
