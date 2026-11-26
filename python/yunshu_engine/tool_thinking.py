"""Recover trailing GLM calls only when generation ends on observation EOS.

Reasoning streams normally until a possible tool marker. Complete trailing calls
are held until the actual terminal token proves the model is awaiting a tool.
Length, cancel, user stops, malformed calls and quoted examples stay reasoning.
"""

from __future__ import annotations

import contextlib
import json
import re

from .tool_format import openai_tools, parse_tool_output


def _complete_calls(text: str) -> bool:
    bodies = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if not bodies or len(bodies) != text.count("<tool_call>"):
        return False
    for body in bodies:
        for tag in ("arg_key", "arg_value"):
            if body.count(f"<{tag}>") != body.count(f"</{tag}>"):
                return False
        if body.lstrip().startswith(("{", "[")):
            try:
                json.loads(body)
            except ValueError:
                return False
    return True


class _Recovery:
    """The recovery state machine: ``feed`` one event, get the events to emit; ``finish`` at the end of the stream."""

    def __init__(self, observation_id, formats, tools):
        self.observation_id = observation_id
        self.formats = formats
        self.tools = tools
        self.marker = "<tool_call>"
        self.pending = ""
        self.candidate = False
        self.disabled = False
        self.done = False  # the terminal event passed
        self.names = {tool["function"]["name"] for tool in openai_tools(tools)}
        self.last_thinking = 0

    def _text_event(self, text, state="reasoning"):
        return text, None, state, None, self.last_thinking, None

    def feed(self, event) -> list:
        out: list = []
        text, token, state, finish, self.last_thinking, lp = event
        if self.disabled:
            return [event]
        if finish is not None:
            # The detokenizer's last partial bytes may arrive on the EOS event.
            if self.candidate:
                self.pending += text
                text = ""
            rescued = False
            if (
                self.candidate
                and finish == "stop"
                and token == self.observation_id
                and _complete_calls(self.pending)
            ):
                calls, remainder = parse_tool_output(
                    self.pending, self.formats, self.tools
                )
                rescued = (
                    bool(calls)
                    and not remainder.strip()
                    and all(c["name"] in self.names for c in calls)
                )
            if self.pending:
                out.append(
                    self._text_event(self.pending, "normal" if rescued else "reasoning")
                )
            out.append((text, token, state, finish, self.last_thinking, lp))
            self.done = True
            return out
        if state != "reasoning":
            if text and self.pending:
                out.append(self._text_event(self.pending))
                self.pending = ""
                self.candidate = False
            out.append(event)
            return out
        self.pending += text
        if not self.candidate:
            at = self.pending.find(self.marker)
            if at >= 0:
                head, self.pending = self.pending[:at], self.pending[at:]
                self.candidate = True
            else:
                # Hold only the marker's possible suffix across tokenizer chunks.
                keep = next(
                    (
                        n
                        for n in range(
                            min(len(self.pending), len(self.marker) - 1), 0, -1
                        )
                        if self.pending.endswith(self.marker[:n])
                    ),
                    0,
                )
                head, self.pending = (
                    (self.pending[:-keep], self.pending[-keep:])
                    if keep
                    else (self.pending, "")
                )
            out.append((head, token, state, finish, self.last_thinking, lp))
        else:
            out.append(("", token, state, finish, self.last_thinking, lp))
        if len(self.pending) > 1024 * 1024:
            out.append(self._text_event(self.pending))
            self.pending = ""
            self.disabled = True
        return out

    def finish(self) -> list:
        if self.done or not self.pending:
            return []
        return [self._text_event(self.pending)]


async def recover_tool_events(events, *, observation_id, formats, tools):
    """The recovery over an async event stream (see ``_Recovery``)."""
    r = _Recovery(observation_id, formats, tools)
    async with contextlib.aclosing(events):
        async for event in events:
            for out in r.feed(event):
                yield out
            if r.done:
                return
    for out in r.finish():
        yield out
