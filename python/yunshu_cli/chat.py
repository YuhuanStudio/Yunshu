"""``yunshu chat`` — an interactive terminal chat with a running Yunshu server.

The pieces: ``chat_stream`` (one streamed request as events), ``chat_render`` (Markdown that grows in place,
reasoning apart from the answer), ``chat_session`` (conversation state, saved chats), ``chat_repl`` (the loop and
the slash commands), ``chat_input`` (prompt_toolkit line editor with history). Heavy imports stay inside the
command so ``yunshu chat --help`` starts at once.
"""

from __future__ import annotations

import sys

import typer

from yunshu_engine.settings import mask_url_userinfo

from ._client import url_option

chat_app = typer.Typer(help="Interactive chat.", no_args_is_help=False)


@chat_app.callback(invoke_without_command=True)
def chat(
    model: str | None = typer.Option(None, "--model", "-m", help="Model name."),
    url: str = url_option("Server URL."),
    system: str | None = typer.Option(None, "--system", "-s", help="System prompt."),
    temperature: float = typer.Option(
        0.7, "--temperature", "-t", help="Sampling temperature."
    ),
    max_tokens: int = typer.Option(2048, "--max-tokens", help="Max output tokens."),
    thinking: bool = typer.Option(
        False, "--thinking", help="Enable thinking/reasoning mode."
    ),
    no_stream: bool = typer.Option(False, "--no-stream", help="Disable streaming."),
):
    """Interactive chat with a Yunshu model (Markdown, reasoning, slash commands; /help inside).

    With text piped in (`echo "hi" | yunshu chat`), answers once in plain text and exits.
    """
    from rich.console import Console

    from ._client import Gateway, GatewayError
    from ._output import fail, is_json
    from .chat_repl import repl, run_turn
    from .chat_session import Session

    if is_json():
        fail(
            "Interactive chat needs a terminal. For JSON use `yunshu --json complete --help`.",
            code=2,
        )

    console = Console()
    piped = not sys.stdin.isatty()
    resolved = model
    if not resolved:
        try:
            resolved = Gateway(url).resolve_model()
        except GatewayError as exc:
            if exc.connect or exc.status == 0:
                from ._client import unreachable

                unreachable(url)
            console.print(
                f"[red]{exc.detail}[/]"
                if exc.status == 401
                else f"[red]The server refused the model list:[/] {exc.detail}"
            )
            raise typer.Exit(1) from None
    if not resolved:
        console.print(
            "[red]No model available.[/] Specify one with --model or start a server with a loaded model."
        )
        raise typer.Exit(1)

    session = Session(
        model=resolved,
        url=url,
        system=system,
        temperature=temperature,
        max_tokens=max_tokens,
        thinking=thinking,
        stream=not no_stream,
    )
    if piped:
        text = sys.stdin.read().strip()
        if not text:
            raise typer.Exit(0)
        session.add_user(text)
        out = run_turn(session, console, plain=True)
        raise typer.Exit(1 if out.failed else 0)

    from .chat_input import make_reader

    console.print(
        f"[bold]Yunshu chat[/] · [cyan]{resolved}[/] · [dim]{mask_url_userinfo(url)} · /help for commands, Esc+Enter for a new line[/]"
    )
    repl(session, console, make_reader(session))
    console.print("[dim]Goodbye.[/]")
