"""The line editor of ``yunshu chat`` (prompt_toolkit): history on disk, slash-command completion, multi-line.

Enter sends. Esc+Enter or Ctrl-J inserts a line break, and a bracketed paste keeps its line breaks
(a pasted block is one message, never several)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings

from .chat_repl import COMMANDS
from .chat_session import Session, history_file


class SlashCompleter(Completer):
    """Tab completes slash commands, and model names after ``/model ``."""

    def __init__(self, session: Session):
        self.session = session

    def get_completions(self, document, complete_event):  # type: ignore[no-untyped-def]
        text = document.text_before_cursor
        if not text.startswith("/") or "\n" in text:
            return
        if " " not in text:
            for c in COMMANDS:
                if c.startswith(text.lower()):
                    yield Completion(c, start_position=-len(text))
        elif text.lower().startswith("/model "):
            prefix = text.split(" ", 1)[1]
            for m in self.session.models_cache:
                if m.startswith(prefix):
                    yield Completion(m, start_position=-len(prefix))


def make_reader(
    session: Session, *, input: Any = None, output: Any = None
) -> Callable[[str], str | None]:
    """``read_line(default) -> text | None`` (None on Ctrl-D). ``input``/``output`` are for tests."""
    path = history_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    kb = KeyBindings()

    @kb.add("escape", "enter")
    @kb.add("c-j")
    def _newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    def toolbar() -> Any:
        think = "thinking on" if session.thinking else "thinking off"
        images = (
            f" · {len(session.pending_images)} image(s) attached"
            if session.pending_images
            else ""
        )
        return HTML(f" {session.model} · {think}{images} · Esc+Enter new line · /help ")

    prompt: PromptSession[str] = PromptSession(
        history=FileHistory(str(path)),
        completer=SlashCompleter(session),
        complete_while_typing=False,
        key_bindings=kb,
        bottom_toolbar=toolbar,
        enable_history_search=True,
        input=input,
        output=output,
    )
    pending_exit = False

    def read_line(default: str = "") -> str | None:
        nonlocal pending_exit
        while True:
            try:
                text = prompt.prompt([("ansigreen bold", "› ")], default=default)
            except EOFError:
                return None
            except KeyboardInterrupt:
                if pending_exit:
                    return None
                pending_exit = True
                print("(Ctrl-C again, Ctrl-D or /exit to leave)")
                default = ""
                continue
            pending_exit = False
            return str(text)

    return read_line
