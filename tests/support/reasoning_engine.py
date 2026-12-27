"""Weightless round-driver events, with incremental UTF-8 decoding and real marker ids.

Special markers are atomic tokenizer ids. Body pieces may split at any byte,
including inside a Unicode character. This exercises the production state machine,
not a second implementation of the reasoning split.
"""

from __future__ import annotations

import codecs
import re
from types import SimpleNamespace

from tests.support.async_events import drain
from yunshu_engine.batch_runner import RunStats
from yunshu_engine.engine import Engine


def runner_events(
    pieces,
    *,
    model="gemma-4-e4b-it",
    opening="<|channel>",
    closing="<channel|>",
    channel=True,
    preopened=False,
    stop=None,
    max_tokens=None,
    tools=False,
    tool_marker="<tool_call>",
    frame=None,
    enable_thinking=True,
    prompt_ids=None,
    prompt_text=None,
    final_tail=b"",
):
    markers = {opening: 10, closing: 11, tool_marker: 12}
    if frame == "harmony":
        markers.update(
            {
                "<|start|>": 20,
                "<|channel|>": 21,
                "<|message|>": 22,
                "<|end|>": 23,
                "<|return|>": 24,
            }
        )
    elif frame == "inkling":
        markers.update({"<|message_model|>": 20, "<|content_text|>": 21})
    bodies = {}
    tokens = []
    for piece in pieces:
        if isinstance(piece, str) and piece in markers:
            tokens.append(markers[piece])
        else:
            token = 100 + len(bodies)
            bodies[token] = piece.encode() if isinstance(piece, str) else piece
            tokens.append(token)

    class Detok:
        def reset(self):
            self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            self.last_segment = ""

        def add_token(self, token):
            data = bodies.get(token, tool_marker.encode() if token == 12 else b"")
            self.last_segment = self.decoder.decode(data)

        def finalize(self):
            self.last_segment = self.decoder.decode(final_tail, final=True)

    async def aiter_tokens(*args, **kwargs):
        for token in tokens:
            yield token

    eng = Engine.__new__(Engine)
    eng._model = None
    eng._model_path = model
    eng._config = {}
    eng._tokenizer = SimpleNamespace(detokenizer=Detok())
    by_id = {value: key for key, value in markers.items()}
    eng._tokenizer.decode = lambda ids: "".join(
        by_id.get(int(t), bodies.get(int(t), b"").decode("utf-8", "ignore"))
        for t in ids
    )
    eng._batch_runner = SimpleNamespace(aiter_tokens=aiter_tokens)
    eng._get_eos_ids = lambda: [2, 24] if frame == "harmony" else [2]
    eng._generation_suppress_ids = lambda: []
    eng._reasoning_markers = lambda: (10, 11, opening, closing, channel)
    eng._tool_call_marker_id = lambda: 12
    eng._tool_guide = lambda *args: None
    if frame == "harmony":
        eng._channel_framing = (
            20,
            21,
            22,
            23,
            {
                "analysis": "reasoning_content",
                "final": "content",
                "commentary": "content",
            },
        )
    elif frame == "inkling":
        eng._message_framing_ids = (20, frozenset({21}), 12)
    prompt = [10] if preopened else [1]
    if preopened and frame == "harmony":
        bodies[10000] = b"analysis"
        prompt = [20, 21, 10000, 22]
    if prompt_text is not None:
        prompt = []
        pattern = "(" + "|".join(re.escape(m) for m in markers) + ")"
        for piece in re.split(pattern, prompt_text):
            if piece in markers:
                prompt.append(markers[piece])
            else:
                for char in piece:
                    token = 20000 + len(bodies)
                    bodies[token] = char.encode()
                    prompt.append(token)
    return drain(
        eng._runner_events_impl(
            prompt if prompt_ids is None else prompt_ids,
            max_tokens=max_tokens if max_tokens is not None else len(tokens) + 1,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            seed=None,
            stop=stop,
            stop_token_ids=None,
            repetition_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            logit_bias=None,
            json_schema=None,
            enable_thinking=enable_thinking,
            thinking_budget=None,
            cancel_event=None,
            stats=RunStats(),
            logprobs=False,
            tools_declared=tools,
        )
    )


def split_events(events):
    return tuple(
        "".join(e[0] for e in events if e[2] == state)
        for state in ("reasoning", "normal")
    )
