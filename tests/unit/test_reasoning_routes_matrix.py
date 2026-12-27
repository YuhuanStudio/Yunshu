"""Real routes, fake token generation: only each protocol's thought field carries reasoning.

Run every UTF-8 thought cut, both output modes, all observed syntaxes. Replay
each SSE/NDJSON response at EVERY byte boundary too, including inside markers
quoted in answer text. No model, server, network connection, or credentials.
"""

import json
from pathlib import Path

import pytest

from tests.support.reasoning_cases import TAG_FORMATS, prepare_case
from tests.support.reasoning_engine import runner_events
from tests.support.template_fixtures import FixtureTokenizer
from tests.support.wire_harness import install
from yunshu_engine import chat_profile, reasoning_parser
from yunshu_engine.request import RequestOutput
from yunshu_engine.sse_frames import SSEFramer

THOUGHT = "私😀"
ANSWER = "答😀 `<think>example</think>`\n```\n[THINK]code[/THINK]\n```"
CALL = '<tool_call>{"name":"f","arguments":{"city":"Taipei"}}</tool_call>'
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}}


def _body(dialect, stream, tools, off):
    base = {"model": "scripted", "stream": stream}
    if dialect == "chat":
        base.update(
            messages=[{"role": "user", "content": "q"}],
            max_tokens=200,
            enable_thinking=not off,
        )
        if tools:
            base["tools"] = [
                {"type": "function", "function": {"name": "f", "parameters": SCHEMA}}
            ]
        return "/v1/chat/completions", base
    if dialect == "responses":
        base.update(
            input="q",
            max_output_tokens=200,
            store=False,
            reasoning={"effort": "none" if off else "high"},
        )
        if tools:
            base["tools"] = [{"type": "function", "name": "f", "parameters": SCHEMA}]
        return "/v1/responses", base
    if dialect == "messages":
        base.update(
            messages=[{"role": "user", "content": "q"}],
            max_tokens=2048,
            thinking={"type": "disabled"}
            if off
            else {"type": "enabled", "budget_tokens": 1024},
        )
        if tools:
            base["tools"] = [{"name": "f", "input_schema": SCHEMA}]
        return "/v1/messages", base
    base.update(
        messages=[{"role": "user", "content": "q"}],
        think=not off,
        options={"num_predict": 200},
    )
    if tools:
        base["tools"] = [
            {"type": "function", "function": {"name": "f", "parameters": SCHEMA}}
        ]
    return "/api/chat", base


def _objects(raw, dialect, stream):
    if not stream:
        return [json.loads(raw)]
    if dialect == "ollama":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    framer = SSEFramer()
    return [frame.json() for frame in framer.feed(raw) if frame.data.startswith("{")]


def _split(objects, dialect, stream):
    thought, text, calls = "", "", []
    if dialect == "chat":
        for obj in objects:
            for choice in obj["choices"]:
                msg = choice.get("delta" if stream else "message") or {}
                thought += msg.get("reasoning_content") or ""
                text += msg.get("content") or ""
                # Names suffice here; native argument parsing has its own matrix.
                calls += [
                    c["function"]["name"]
                    for c in msg.get("tool_calls") or []
                    if c.get("function", {}).get("name")
                ]
    elif dialect == "responses":
        final = objects[-1]["response"] if stream else objects[0]
        for item in final["output"]:
            if item["type"] == "reasoning":
                thought += "".join(s["text"] for s in item.get("summary") or [])
            elif item["type"] == "message":
                text += "".join(c.get("text", "") for c in item["content"])
            elif item["type"] == "function_call":
                calls.append(item["name"])
        if stream:
            # The final object and the deltas must independently agree.
            assert thought == "".join(
                o.get("delta", "")
                for o in objects
                if o.get("type") == "response.reasoning_summary_text.delta"
            )
            assert text == "".join(
                o.get("delta", "")
                for o in objects
                if o.get("type") == "response.output_text.delta"
            )
    elif dialect == "messages":
        for obj in objects:
            if stream:
                delta = obj.get("delta") or {}
                thought += delta.get("thinking", "")
                text += delta.get("text", "")
                block = obj.get("content_block") or {}
                if block.get("type") == "tool_use":
                    calls.append(block["name"])
            else:
                for block in obj["content"]:
                    thought += block.get("thinking", "")
                    text += block.get("text", "")
                    if block["type"] == "tool_use":
                        calls.append(block["name"])
    else:
        for obj in objects:
            msg = obj.get("message") or {}
            thought += msg.get("thinking") or ""
            text += msg.get("content") or ""
            calls += [c["function"]["name"] for c in msg.get("tool_calls") or []]
    return thought, text, calls


def _transport_cuts(raw, dialect):
    expected = _objects(raw, dialect, True)
    for cut in range(len(raw) + 1):
        if dialect == "ollama":
            # NDJSON lines, like SSE frames, decode only after their byte delimiter.
            pending, objects = b"", []
            for chunk in (raw[:cut], raw[cut:]):
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    if line.strip():
                        objects.append(json.loads(line))
            if pending.strip():
                objects.append(json.loads(pending))
        else:
            framer = SSEFramer()
            frames = framer.feed(raw[:cut]) + framer.feed(raw[cut:])
            objects = [frame.json() for frame in frames if frame.data.startswith("{")]
        assert objects == expected, cut


def _replay_client(monkeypatch):
    client, eng = install(monkeypatch)
    replay = []

    async def generate_stream(**kwargs):
        acc = ""
        for n, (text, _token, state, finish, thinking, _lp) in enumerate(replay, 1):
            acc += text
            yield RequestOutput(
                request_id="cut",
                new_text=text,
                output_text=acc,
                current_state=state,
                prompt_tokens=7,
                completion_tokens=n,
                reasoning_tokens=thinking,
                finished=finish is not None,
                finish_reason=finish,
            )

    monkeypatch.setattr(eng, "generate_stream", generate_stream)
    return client, replay


@pytest.mark.parametrize(
    "case", [*TAG_FORMATS, ("harmony", "", "", False), ("inkling", "", "", False)]
)
@pytest.mark.parametrize("scenario", ["answer", "stop", "length", "off", "tools"])
def test_all_routes_keep_thought_in_its_protocol_field(monkeypatch, case, scenario):
    model, opening, closing, channel = case
    frame = model if model in ("harmony", "inkling") else None
    if frame == "inkling":
        model, opening, closing = (
            "checkpoint-inkling",
            "<|content_thinking|>",
            "<|end_message|>",
        )
        tok = FixtureTokenizer("inkling2")
        monkeypatch.setattr(reasoning_parser, "_CHECKPOINT", {})
        reasoning_parser.declare_reasoning_format(
            model, tok.chat_template, "inkling2_loop", profile=chat_profile.derive(tok)
        )
    elif frame == "harmony":
        model, opening, closing = "gpt-oss-20b", "<unused-think>", "<unused-close>"
    else:
        prepare_case(monkeypatch, model, opening, closing)
    client, replay = _replay_client(monkeypatch)
    expected = (
        "" if scenario == "off" else THOUGHT,
        "" if scenario in ("length", "tools") else ANSWER,
        ["f"] if scenario == "tools" else [],
    )
    for cut in range(len(THOUGHT.encode()) + 1):
        raw = THOUGHT.encode()
        body = [raw[:cut], raw[cut:]]
        answer = CALL if scenario == "tools" else ANSWER
        if scenario == "stop":
            answer += "HALTnever"
        if frame == "harmony":
            pieces = (
                body
                if scenario == "length"
                else [
                    *body,
                    "<|end|>",
                    "<|start|>",
                    "assistant",
                    "<|channel|>",
                    "final",
                    "<|message|>",
                    answer,
                    "<|return|>",
                ]
            )
            if scenario == "off":
                pieces = ["<|channel|>", "final", "<|message|>", answer, "<|return|>"]
        elif frame == "inkling":
            pieces = (
                body
                if scenario == "length"
                else [
                    *body,
                    closing,
                    "<|message_model|>",
                    "<|content_text|>",
                    answer,
                    closing,
                ]
            )
            if scenario == "off":
                pieces = ["<|message_model|>", "<|content_text|>", answer, closing]
        else:
            pieces = body if scenario == "length" else [*body, closing, answer]
            if scenario == "off":
                pieces = [answer]
        replay[:] = runner_events(
            pieces,
            model=model,
            opening=opening,
            closing=closing,
            channel=channel,
            # Omitting the generated opening is valid only when the rendered
            # prompt already opened the thought, independently of family.
            preopened=scenario != "off",
            frame=frame,
            tools=scenario == "tools",
            enable_thinking=scenario != "off",
            stop=["HALT"],
            max_tokens=len(pieces) if scenario == "length" else None,
        )
        for dialect in ("chat", "responses", "messages", "ollama"):
            for stream in (False, True):
                path, request = _body(
                    dialect, stream, scenario == "tools", scenario == "off"
                )
                response = client.post(path, json=request)
                assert response.status_code == 200, response.text
                objects = _objects(response.content, dialect, stream)
                assert _split(objects, dialect, stream) == expected, (
                    dialect,
                    stream,
                    cut,
                    response.text,
                )
                if stream and cut == 0:
                    _transport_cuts(response.content, dialect)


PROMPT_RECORDS = json.loads(
    (Path(__file__).parents[1] / "fixtures/reasoning_prompt_states.json").read_text()
)


@pytest.mark.parametrize("record", PROMPT_RECORDS, ids=lambda r: str(r["id"]))
def test_plain_replies_for_every_template_through_all_routes(monkeypatch, record):
    client, replay = _replay_client(monkeypatch)
    raw = "Hello 思考😀".encode()
    for prompt in record["prompts"]:
        if "tail" not in prompt:
            continue  # the explicit unsupported thinking-off rejection is pinned separately
        expected = (
            (raw.decode(), "", []) if prompt["preopened"] else ("", raw.decode(), [])
        )
        # Whole, then a cut inside a multi-byte character. Exhaustive engine
        # cuts live in test_reasoning_template_plain_replies.py.
        for pieces in ([raw], [raw[:-2], raw[-2:]]):
            replay[:] = runner_events(
                pieces,
                model=record["source"],
                opening=record["opening"],
                closing=record["closing"],
                channel=record["opening"] == "<|channel>",
                frame=record["frame"],
                prompt_text=prompt["tail"],
                enable_thinking={"default": None, "on": True, "off": False}[
                    prompt["mode"]
                ],
                tools=prompt["after_tool"],
            )
            for dialect in ("chat", "responses", "messages", "ollama"):
                for stream in (False, True):
                    path, request = _body(
                        dialect, stream, prompt["after_tool"], prompt["mode"] == "off"
                    )
                    response = client.post(path, json=request)
                    assert response.status_code == 200, response.text
                    assert (
                        _split(
                            _objects(response.content, dialect, stream), dialect, stream
                        )
                        == expected
                    )


@pytest.mark.parametrize("scenario", ["gemma", "mistral", "cohere", "harmony-stop"])
def test_control_boundaries_and_held_final_text_through_all_routes(
    monkeypatch, scenario
):
    client, replay = _replay_client(monkeypatch)
    if scenario == "harmony-stop":
        replay[:] = runner_events(
            [
                "<|channel|>",
                "final",
                "<|message|>",
                "ST",
                "<|end|>",
                "<|channel|>",
                "analysis",
                "<|message|>",
                THOUGHT,
            ],
            model="gpt-oss-20b",
            frame="harmony",
            opening="<unused>",
            closing="</unused>",
            channel=False,
            stop=["STOP"],
        )
        expected = (THOUGHT, "ST", [])
    else:
        model, opening, closing, channel = {
            "gemma": ("gemma-4", "<|channel>", "<channel|>", True),
            "mistral": ("Mistral-Small", "[THINK]", "[/THINK]", False),
            "cohere": ("command-r", "<|START_THINKING|>", "<|END_THINKING|>", False),
        }[scenario]
        replay[:] = runner_events(
            [
                "before",
                opening,
                ("thought\n" if channel else "") + THOUGHT,
                closing,
                "after",
            ],
            model=model,
            opening=opening,
            closing=closing,
            channel=channel,
        )
        expected = (THOUGHT, "beforeafter", [])
    for dialect in ("chat", "responses", "messages", "ollama"):
        for stream in (False, True):
            path, request = _body(dialect, stream, False, False)
            response = client.post(path, json=request)
            assert response.status_code == 200, response.text
            assert (
                _split(_objects(response.content, dialect, stream), dialect, stream)
                == expected
            ), (dialect, stream, response.text)
            if stream:
                _transport_cuts(response.content, dialect)
