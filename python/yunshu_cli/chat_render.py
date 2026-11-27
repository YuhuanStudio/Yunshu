"""Terminal rendering of one streamed answer: Markdown that grows in place, reasoning kept apart.

Reasoning (the server's ``reasoning_content``) streams as a small dim window under a "Thinking" line, then
collapses to one summary line when the answer starts (``/reasoning`` keeps it expanded). The answer is
re-rendered as Markdown while it streams; once it is taller than the screen, finished blocks are printed
above the live region so a long answer never redraws more than one screen.
"""

from __future__ import annotations

import time
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text

_WINDOW = 5  # dim reasoning lines shown while thinking
_REFRESH = 12


def split_complete_blocks(buf: str) -> int:
    """Index just past the last blank line that is outside a code fence (0 when there is none).

    Everything before it is finished blocks that can be committed to the scrollback."""
    best, pos, fenced = 0, 0, False
    for line in buf.split("\n"):
        end = pos + len(line) + 1
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        elif not fenced and line.strip() == "" and pos > 0 and end <= len(buf):
            best = end
        pos = end
    return best


def format_stats(
    stats: dict[str, Any], *, ttft_s: float | None, tok_s: float | None
) -> str:
    """The dim footer after an answer: TTFT, decode speed, token counts, cached prompt tokens."""
    ttft = stats.get("ttft_ms")
    ttft_s = ttft / 1000 if isinstance(ttft, (int, float)) else ttft_s
    tps = stats.get("decode_tps") or tok_s
    parts = []
    if ttft_s is not None:
        parts.append(f"TTFT {ttft_s:.2f}s")
    if tps:
        parts.append(f"{tps:.1f} tok/s")
    out = stats.get("completion_tokens")
    if out:
        parts.append(f"{out} out")
    prompt = stats.get("prompt_tokens")
    if prompt:
        cached = stats.get("cached_tokens") or 0
        parts.append(f"{prompt} in" + (f" ({cached} cached)" if cached else ""))
    return " · ".join(parts)


class StreamRenderer:
    """Feed it the events of one turn; ``finish()`` leaves the final render in the scrollback."""

    def __init__(self, console: Console, *, keep_reasoning: bool = False):
        self.console = console
        self.keep_reasoning = keep_reasoning
        self._content = ""
        self._committed = 0
        self._reasoning = ""
        self._live: Live | None = None
        self._t_think: float | None = None
        self._think_s: float | None = None
        self._phase = "idle"

    # -- live region -------------------------------------------------
    def _start(self, renderable: Any, *, transient: bool) -> None:
        self._stop()
        self._live = Live(
            renderable,
            console=self.console,
            refresh_per_second=_REFRESH,
            transient=transient,
            vertical_overflow="visible",
        )
        self._live.start()

    def _stop(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None

    # -- events ------------------------------------------------------
    def reasoning(self, text: str) -> None:
        if self._phase == "idle":
            self._phase = "thinking"
            self._t_think = time.perf_counter()
            self._start(self._thinking_view(), transient=True)
        self._reasoning += text
        if self._live is not None:
            self._live.update(self._thinking_view())

    def content(self, text: str) -> None:
        if self._phase != "answering":
            self._end_thinking()
            self._phase = "answering"
            self._start(Text(""), transient=False)
        self._content += text
        self._commit_if_tall()
        if self._live is not None:
            self._live.update(Markdown(self._content[self._committed :]))

    def tool_calls(self, calls: list[Any]) -> None:
        self._end_thinking()
        self._stop()
        for call in calls:
            line = Text("⚙ ", style="yellow")
            line.append(call.name or "?", style="bold yellow")
            line.append(f" {call.arguments}", style="yellow")
            self.console.print(line)

    def finish(self) -> None:
        self._end_thinking()
        self._stop()

    # -- helpers -----------------------------------------------------
    def _thinking_view(self) -> Group:
        elapsed = time.perf_counter() - (self._t_think or time.perf_counter())
        lines = self._reasoning.strip().splitlines()[-_WINDOW:]
        head = Text(f"◔ Thinking… {elapsed:.0f}s", style="dim")
        body = Text(
            "\n".join(lines), style="dim italic", no_wrap=False, overflow="ellipsis"
        )
        return Group(head, body)

    def _end_thinking(self) -> None:
        if self._phase != "thinking":
            return
        self._think_s = time.perf_counter() - (self._t_think or time.perf_counter())
        self._stop()  # transient: the window disappears
        words = len(self._reasoning.split())
        if self.keep_reasoning:
            self.console.print(Text(f"▾ Thought for {self._think_s:.1f}s", style="dim"))
            self.console.print(Text(self._reasoning.strip(), style="dim italic"))
        else:
            self.console.print(
                Text(
                    f"▸ Thought for {self._think_s:.1f}s ({words} words)  /reasoning to expand",
                    style="dim",
                )
            )
        self._phase = "idle"

    def _commit_if_tall(self) -> None:
        pending = self._content[self._committed :]
        if pending.count("\n") + 1 < max(self.console.height - 6, 8):
            return
        cut = split_complete_blocks(pending)
        if cut and self._live is not None:
            self._live.console.print(Markdown(pending[:cut]))
            self._committed += cut


class PlainRenderer:
    """Piped output: the answer as plain text on stdout, nothing else."""

    def __init__(self, console: Console):
        self.console = console

    def reasoning(self, text: str) -> None:
        pass

    def content(self, text: str) -> None:
        self.console.out(text, end="", highlight=False)

    def tool_calls(self, calls: list[Any]) -> None:
        for call in calls:
            self.console.out(
                f"\n[tool call] {call.name} {call.arguments}", highlight=False
            )

    def finish(self) -> None:
        self.console.out("")
