"""Yunshu CLI — command-line interface for the Yunshu workbench and its inference engine.

Getting started: doctor, pull, serve, service. Inference commands (talk to a
running server): complete, embed, tokenize, rerank, transcribe, speak, ocr, image.
Management: chat, model, config, status, launch, eval, bench, diagnose. Every
command honors the global ``--json`` flag for agent use.
"""

from __future__ import annotations

import os

import typer
from rich.console import Console

console = Console()
app = typer.Typer(
    name="yunshu",
    help="Yunshu: an AI workbench on your own Mac, and the inference engine under it.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


DEFAULT_GATEWAY_URL = "http://localhost:8000"


def _print_version(value: bool) -> None:
    if value:
        from yunshu_engine.version import yunshu_version

        typer.echo(f"yunshu {yunshu_version()}")
        raise typer.Exit()


def _bypass_proxy_for_loopback() -> None:
    """httpx honours the system / HTTP(S)_PROXY proxy even for localhost (it ignores the macOS exceptions list): a local proxy app then answers
    503 for a gateway that is simply down and ``status`` reported "unhealthy" with exit 0 instead of a connect failure. Loopback never goes through a proxy."""
    have = [
        h
        for h in os.environ.get("NO_PROXY", os.environ.get("no_proxy", "")).split(",")
        if h
    ]
    for h in ("localhost", "127.0.0.1", "::1"):
        if h not in have:
            have.append(h)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = ",".join(have)


@app.callback()
def _global_options(
    ctx: typer.Context,
    url: str = typer.Option(
        DEFAULT_GATEWAY_URL,
        "--url",
        "-u",
        envvar="YUNSHU_GATEWAY_URL",
        help="Gateway URL (forwarded to all subcommands that talk to the server).",
    ),
    json_out: bool = typer.Option(
        False,
        "--json",
        help="Machine-readable JSON on stdout (for agents/scripts). Exit code signals "
        "success (0) or failure (non-zero).",
    ),
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        is_eager=True,
        callback=_print_version,
        help="Print the Yunshu version and exit.",
    ),
) -> None:
    """Top-level options shared by every subcommand."""
    from ._output import set_json_mode

    ctx.ensure_object(dict)
    _bypass_proxy_for_loopback()
    ctx.obj["url"] = url
    ctx.obj["json"] = json_out
    import sys

    previous_stdout = sys.stdout
    set_json_mode(json_out)

    def restore_output() -> None:
        sys.stdout = previous_stdout
        set_json_mode(False)

    ctx.call_on_close(restore_output)
    # Only propagate to the env var when the URL was EXPLICITLY supplied
    # (via --url or YUNSHU_GATEWAY_URL); the option default
    # `DEFAULT_GATEWAY_URL` would otherwise force every leaf subcommand
    # into "talk to live gateway" mode even when the user expected the
    # local fallback (e.g. `yunshu model list --dir /path` should scan
    # disk, not query http://localhost:8000).
    try:
        # Compare by name: typer >= 0.27 vendors its own click, so the enum class
        # differs from click.core.ParameterSource.
        src = ctx.get_parameter_source("url")
        if getattr(src, "name", None) in ("COMMANDLINE", "ENVIRONMENT"):
            os.environ["YUNSHU_GATEWAY_URL"] = url
    except Exception:
        # Click/Typer version without parameter-source introspection —
        # fall back to setting unconditionally (legacy behavior).
        os.environ["YUNSHU_GATEWAY_URL"] = url


from .benchmark import bench_app
from .cache import cache_app
from .chat import chat_app
from .completion import completion
from .config import config_app
from .console_cmd import console_command
from .diagnose import diagnose_app
from .doctor import doctor
from .eval import eval_app
from .install import install as install_command
from .integrations import launch_app
from .keys import keys_app
from .mcp import mcp_app
from .model import model_app, pull
from .prepare import prepare
from .serve import serve_app
from .service import service_app
from .setup import setup
from .status import status_app
from .statusline import statusline_app
from .top import top
from .tune import tune_app

_START = "Get started"
_SERVER = "Server and models"
_TOOLS = "Evaluate and diagnose"
_INFER = "Inference (calls a running server)"

app.command("setup", rich_help_panel=_START)(setup)
app.command("top", rich_help_panel=_SERVER)(top)
app.command("console", rich_help_panel=_SERVER)(console_command)
app.command("completion", rich_help_panel=_START)(completion)
app.command("doctor", rich_help_panel=_START)(doctor)
app.command("install", rich_help_panel=_START)(install_command)
app.command("pull", rich_help_panel=_START)(pull)
app.command("prepare", rich_help_panel=_SERVER)(prepare)
app.add_typer(serve_app, name="serve", rich_help_panel=_START)
app.add_typer(service_app, name="service", rich_help_panel=_START)
app.add_typer(chat_app, name="chat", rich_help_panel=_START)
app.add_typer(model_app, name="model", rich_help_panel=_SERVER)
# spelling of `model`; one line in --help
app.add_typer(model_app, name="models", hidden=True)
app.add_typer(config_app, name="config", rich_help_panel=_SERVER)
app.add_typer(keys_app, name="keys", rich_help_panel=_SERVER)
app.add_typer(mcp_app, name="mcp", rich_help_panel=_SERVER)
app.add_typer(status_app, name="status", rich_help_panel=_SERVER)
app.add_typer(launch_app, name="launch", rich_help_panel=_SERVER)
app.add_typer(statusline_app, name="statusline", rich_help_panel=_TOOLS)
app.add_typer(eval_app, name="eval", rich_help_panel=_TOOLS)
app.add_typer(bench_app, name="bench", rich_help_panel=_TOOLS)
app.add_typer(tune_app, name="tune", rich_help_panel=_TOOLS)
app.add_typer(diagnose_app, name="diagnose", rich_help_panel=_TOOLS)
app.add_typer(cache_app, name="cache", rich_help_panel=_SERVER)

# Top-level single-shot inference commands (complete/embed/tokenize/rerank/transcribe/
# speak/ocr/image) — the agent-facing surface, all JSON-capable + non-interactive.
from .infer import register as register_infer

_n = len(app.registered_commands)
register_infer(app)
for _cmd in app.registered_commands[_n:]:
    _cmd.rich_help_panel = _INFER


def hoist_json(argv: list[str]) -> list[str]:
    """``--json`` is a global option; users type it after the subcommand too (``yunshu status --json``, as with
    ``gh``/``kubectl``). Move it to the front so both spellings work. Arguments after a bare ``--`` are left alone."""
    head = argv[: argv.index("--")] if "--" in argv else argv
    if "--json" not in head:
        return argv
    rest = argv[len(head) :]
    return ["--json", *(a for a in head if a != "--json"), *rest]


def main() -> None:
    """Console-script entry point. In --json mode, wrap the Typer app so Click usage errors
    (missing/invalid arguments, unknown options) are reported as a JSON error object on the
    real stdout with a non-zero exit — an agent parsing stdout always gets JSON, never an
    empty stream. The normal (non-JSON) path runs the app unchanged."""
    import sys

    args = hoist_json(sys.argv[1:])
    from yunshu_engine.settings import ConfigFileError

    if "--json" not in args:
        try:
            app(prog_name="yunshu")
        except ConfigFileError as e:
            print(e, file=sys.stderr)
            raise SystemExit(2) from None
        return

    import json as _json

    try:  # typer >= 0.27 vendors its own click; older releases use the real one
        from typer._click import exceptions as click_exc
    except ImportError:
        from click import exceptions as click_exc

    try:
        rv = app(args=args, prog_name="yunshu", standalone_mode=False)
    except click_exc.ClickException as e:
        # sys.__stdout__ (not sys.stdout, which --json has swapped to stderr) is the real
        # stdout — the group callback that swaps it runs before subcommand arg validation.
        print(_json.dumps({"error": e.format_message()}), file=sys.__stdout__)
        raise SystemExit(e.exit_code or 2) from None
    except typer.Abort:
        raise SystemExit(1) from None
    except ConfigFileError as e:
        print(_json.dumps({"error": str(e)}), file=sys.__stdout__)
        raise SystemExit(2) from None
    # typer.Exit(code) from a command surfaces as the return value under standalone_mode=False
    if isinstance(rv, int) and rv != 0:
        raise SystemExit(rv)
