"""The ``yunshu chat`` loop: read a line, run a slash command or stream one turn, repeat.

The line editor is injected (``read_line``), so the loop is tested with scripted input and a fake endpoint."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.text import Text

from yunshu_engine.settings import mask_url_userinfo

from ._client import Gateway, GatewayError
from .chat_render import PlainRenderer, StreamRenderer, format_stats
from .chat_session import (
    Session,
    image_data_url,
    list_saved,
    load_chat,
    save_chat,
)
from .chat_stream import ChatError, Turn, cancel_request, complete_turn, stream_turn

HELP = (
    ("/help", "this list"),
    ("/model [name]", "list the served models, or switch to one"),
    ("/system [text]", "show or set the system prompt (keeps the conversation)"),
    ("/clear", "forget the conversation (the system prompt stays)"),
    ("/retry", "ask again for the last answer"),
    ("/undo", "drop the last question and answer"),
    ("/image <path>", "attach an image to the next message (vision models)"),
    ("/thinking", "toggle the model's thinking mode"),
    ("/reasoning", "toggle showing the full reasoning instead of a one-line summary"),
    ("/set temperature|max_tokens <n>", "change a sampling setting"),
    (
        "/tools <file.json>",
        "send these OpenAI tool definitions with each request (/tools off)",
    ),
    ("/result <text>", "answer the pending tool call(s) the model made"),
    (
        "/save [file]",
        "save the conversation as JSON (default: the Yunshu chat directory)",
    ),
    ("/load <file>", "load a saved conversation"),
    (
        "/stats",
        "TTFT, decode speed and cache use of the last answer and of this session",
    ),
    ("/exit", "leave (Ctrl-D too)"),
)
COMMANDS = tuple(c.split()[0] for c, _ in HELP) + ("/quit",)


@dataclass
class Outcome:
    quit: bool = False
    resend: bool = False  # /retry, /result: run the conversation again
    # text to put back in the input line (a question the server could not answer)
    refill: str = ""
    failed: bool = False  # the server did not give a whole answer


def is_command(line: str) -> bool:
    head = line.split(None, 1)[0] if line.strip() else ""
    return head.startswith("/") and head.count("/") == 1


def _err(console: Console, message: str) -> None:
    console.print(Text(mask_url_userinfo(message), style="red"))


def _info(console: Console, message: str) -> None:
    console.print(Text(message, style="dim"))


def stats_line(session: Session, turn: Turn) -> str:
    ttft = turn.client_ttft()
    out = session.last_stats.get("completion_tokens")
    decode = (turn.t_end - turn.t_first) if turn.t_end and turn.t_first else None
    tok_s = out / decode if out and decode and decode > 0 else None
    return format_stats(session.last_stats, ttft_s=ttft, tok_s=tok_s)


def show_stats(session: Session, console: Console) -> None:
    s, t = session.last_stats, session.totals
    if not s:
        _info(console, "No answer yet.")
        return
    console.print(
        Text("last answer: " + format_stats(s, ttft_s=None, tok_s=None), style="cyan")
    )
    if isinstance(s.get("cache"), dict):
        cache = s["cache"]
        console.print(
            Text(
                f"prefix cache: {cache.get('tier')}, {cache.get('cached_tokens')} tokens",
                style="dim",
            )
        )
    avg = f"{t['out'] / t['decode_s']:.1f} tok/s" if t["decode_s"] else "n/a"
    console.print(
        Text(
            f"session: {int(t['turns'])} answers · {int(t['out'])} tokens out · {int(t['in'])} in"
            f" ({int(t['cached'])} cached) · decode {avg}",
            style="cyan",
        )
    )


def handle_command(session: Session, console: Console, line: str) -> Outcome:
    cmd, _, arg = line.strip().partition(" ")
    cmd, arg = cmd.lower(), arg.strip()
    if cmd in ("/exit", "/quit", "/q"):
        return Outcome(quit=True)
    if cmd == "/help":
        for name, text in HELP:
            console.print(Text.assemble((f"{name:<34}", "bold"), (text, "dim")))
        console.print(
            Text(
                "Enter sends · Esc+Enter or Ctrl-J new line · paste keeps line breaks · Ctrl-C cancels an answer",
                style="dim",
            )
        )
    elif cmd == "/clear":
        session.clear()
        _info(console, "Conversation cleared.")
    elif cmd == "/model":
        _cmd_model(session, console, arg)
    elif cmd == "/system":
        if arg:
            session.set_system(arg)
            _info(console, "System prompt set.")
        else:
            _info(console, session.system or "(no system prompt)")
    elif cmd == "/thinking":
        session.thinking = not session.thinking
        _info(console, f"Thinking {'on' if session.thinking else 'off'}.")
    elif cmd == "/reasoning":
        session.show_reasoning = not session.show_reasoning
        _info(
            console,
            f"Reasoning {'shown in full' if session.show_reasoning else 'collapsed to one line'}.",
        )
    elif cmd == "/image":
        try:
            session.pending_images.append(image_data_url(arg))
            _info(
                console,
                f"Image attached ({len(session.pending_images)} for the next message).",
            )
        except ValueError as exc:
            _err(console, str(exc))
    elif cmd == "/set":
        _cmd_set(session, console, arg)
    elif cmd == "/tools":
        _cmd_tools(session, console, arg)
    elif cmd == "/result":
        return _cmd_result(session, console, arg)
    elif cmd == "/save":
        try:
            _info(console, f"Saved to {save_chat(session, arg or None)}")
        except OSError as exc:
            _err(console, f"Not saved: {exc}")
    elif cmd == "/load":
        _cmd_load(session, console, arg)
    elif cmd == "/stats":
        show_stats(session, console)
    elif cmd == "/retry":
        while session.messages and session.messages[-1]["role"] in (
            "assistant",
            "tool",
        ):
            session.messages.pop()
        if not session.messages or session.messages[-1]["role"] != "user":
            _err(console, "Nothing to retry.")
        else:
            return Outcome(resend=True)
    elif cmd == "/undo":
        while session.messages and session.messages[-1]["role"] != "user":
            session.messages.pop()
        if session.messages:
            session.messages.pop()
            _info(console, "Last exchange dropped.")
        else:
            _err(console, "Nothing to undo.")
    else:
        _err(console, f"Unknown command {cmd}. /help lists them.")
    return Outcome()


def _cmd_model(session: Session, console: Console, arg: str) -> None:
    try:
        ids = [str(m.get("id")) for m in Gateway(session.url).models()]
    except GatewayError as exc:
        ids = []
        if not arg:
            _err(console, f"Cannot list models: {exc.detail}")
            return
    session.models_cache = ids
    if not arg:
        for mid in ids:
            console.print(
                Text(
                    f"{'*' if mid == session.model else ' '} {mid}",
                    style="cyan" if mid == session.model else "",
                )
            )
        return
    if ids and arg not in ids:
        _err(console, f"The server does not serve {arg!r}. /model lists what it does.")
        return
    session.model = arg
    _info(console, f"Model: {arg}")


def _cmd_set(session: Session, console: Console, arg: str) -> None:
    key, _, value = arg.partition(" ")
    try:
        if key == "temperature":
            session.temperature = float(value)
        elif key == "max_tokens":
            session.max_tokens = int(value)
        else:
            raise ValueError(key)
    except ValueError:
        _err(console, "Usage: /set temperature <number> | /set max_tokens <integer>")
        return
    _info(console, f"{key} = {value.strip()}")


def _cmd_tools(session: Session, console: Console, arg: str) -> None:
    if arg in ("off", ""):
        session.tools = []
        _info(console, "Tools off." if arg else "Usage: /tools <file.json> | off")
        return
    try:
        tools = json.loads(Path(arg).expanduser().read_text(encoding="utf-8"))
        if not isinstance(tools, list):
            raise ValueError("expected a JSON list of tool definitions")
    except (OSError, ValueError) as exc:
        _err(console, f"Cannot read tools: {exc}")
        return
    session.tools = tools
    _info(console, f"{len(tools)} tool(s) will be sent with each request.")


def _cmd_result(session: Session, console: Console, arg: str) -> Outcome:
    if not session.pending_calls:
        _err(console, "The model has no tool call waiting for a result.")
        return Outcome()
    for call in session.pending_calls:
        session.messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id or f"call_{call.index}",
                "content": arg,
            }
        )
    session.pending_calls.clear()
    return Outcome(resend=True)


def _cmd_load(session: Session, console: Console, arg: str) -> None:
    if not arg:
        names = [p.name for p in list_saved()]
        _info(
            console,
            "Saved chats: "
            + (", ".join(names) if names else "none")
            + "\nUsage: /load <file>",
        )
        return
    try:
        n = load_chat(session, arg)
    except ValueError as exc:
        _err(console, str(exc))
        return
    _info(console, f"Loaded {n} message(s).")


def run_turn(session: Session, console: Console, *, plain: bool = False) -> Outcome:
    """Send the conversation, render the answer. Returns what to do next; never raises on server trouble."""
    turn = Turn()
    renderer: Any = (
        PlainRenderer(console)
        if plain
        else StreamRenderer(console, keep_reasoning=session.show_reasoning)
    )
    payload = session.payload()
    try:
        if session.stream:
            for kind, text in stream_turn(session.url, payload, turn):
                if kind == "reasoning":
                    renderer.reasoning(text)
                elif kind == "content":
                    renderer.content(text)
        else:
            complete_turn(session.url, payload, turn)
            if turn.reasoning:
                renderer.reasoning(turn.reasoning)
            if turn.content:
                renderer.content(turn.content)
        renderer.finish()
        if turn.tool_calls:
            renderer.tool_calls(turn.tool_calls)
    except KeyboardInterrupt:
        # a second ^C while cancelling must not skip the cancel (the server would keep generating)
        for step in (
            renderer.finish,
            lambda: cancel_request(session.url, turn.request_id),
        ):
            for _ in range(3):
                try:
                    step()
                    break
                except KeyboardInterrupt:
                    continue
        if turn.content:
            session.messages.append({"role": "assistant", "content": turn.content})
        _info(
            console,
            f"^C cancelled after {len(turn.content.split())} words; the partial answer stays in the conversation.",
        )
        return Outcome()
    except ChatError as exc:
        renderer.finish()
        if turn.content:  # part of the answer is on screen: keep it, and the question
            session.messages.append({"role": "assistant", "content": turn.content})
            _err(
                console,
                f"The answer was cut off ({exc}). The part above stays in the conversation; "
                "/retry asks again.",
            )
            return Outcome(failed=True)
        text = session.drop_unanswered_user()
        if exc.connect:
            _err(
                console,
                f"Cannot reach the server at {mask_url_userinfo(session.url)}. Start it with `yunshu serve`; your message is back in the input line.",
            )
        elif exc.status:
            _err(console, f"The server answered {exc.status}: {exc}")
        else:
            _err(console, str(exc))
        return Outcome(refill=text, failed=True)
    session.record_turn(turn)
    if turn.finish_reason == "length":
        note = (
            f"The answer stopped at the {session.max_tokens}-token limit "
            "(/set max_tokens <n> or --max-tokens raises it)."
        )
        if plain:  # stdout is the answer
            typer.echo(note, err=True)
        else:
            _info(console, note)
    if not plain:
        console.print(Text(stats_line(session, turn), style="dim"))
    return Outcome()


def repl(
    session: Session, console: Console, read_line: Callable[[str], str | None]
) -> None:
    """``read_line(default)`` returns the next input, ``None`` on Ctrl-D."""
    refill = ""
    while True:
        line = read_line(refill)
        refill = ""
        if line is None:
            break
        line = line.strip()
        if not line:
            continue
        if is_command(line):
            out = handle_command(session, console, line)
            if out.quit:
                break
            if not out.resend:
                continue
        else:
            session.add_user(line)
        out = run_turn(session, console)
        refill = out.refill
        console.print()
