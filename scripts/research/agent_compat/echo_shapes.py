#!/usr/bin/env python3
"""How real coding agents change a reply when they send it back (B-016).

The scripted recording server of ``census.py`` answers one tool turn whose reply has the shapes that can be lost on
the way back: reasoning, text with outer blank space, tool arguments written compactly with the keys in an order of
their own and non-ASCII values. The agent's next request is compared with what was sent. CPU only: the agents run in
the census sandbox (isolated HOME, loopback only); nothing but the synthetic strings below is involved.

    AGENTIC_SRC=scripts/research/agentic python echo_shapes.py OUT_DIR [claude codex opencode]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

THINK = "\n  I should list the files first.\n\n"
TEXT = "\n\n  Listing the files now.  \n\n"
# compact, the second schema key first, non-ASCII: any re-serialisation shows
ARGS = {
    "claude": '{"description":"list é 中","command":"ls -a"}',
    "codex": '{"workdir":".","cmd":"ls -a # é 中"}',
    "opencode": '{"description":"list é 中","command":"ls -a"}',
}
TOOL = {"claude": "Bash", "codex": "exec_command", "opencode": "bash"}
# further calls of the same Claude Code reply: an absent optional key with a default, a number written as a string
MORE = [
    ("Edit", '{"file_path":"/x/a.py","old_string":"a","new_string":"b "}'),
    ("Read", '{"file_path":"/x/a.py","limit":"5"}'),
    ("Write", '{"file_path":"/x/b.py","content":"x = 1  \\n\\n\\n"}'),
]


def echoed(agent: str, body: dict) -> dict:
    """The assistant reply as the request ``body`` carries it: reasoning, text, arguments (``None`` when absent)."""
    out: dict = {"reasoning": None, "text": None, "arguments": None}
    if agent == "claude":
        for message in body.get("messages") or []:
            if message.get("role") != "assistant" or not isinstance(
                message.get("content"), list
            ):
                continue
            for block in message["content"]:
                if block.get("type") == "thinking":
                    out["reasoning"] = block.get("thinking")
                elif block.get("type") == "text":
                    out["text"] = block.get("text")
                elif block.get("type") == "tool_use":
                    out["arguments"] = block.get("input")
    elif agent == "codex":
        for item in body.get("input") or []:
            kind = item.get("type")
            if kind == "reasoning":
                parts = item.get("content") or item.get("summary") or []
                out["reasoning"] = "".join(p.get("text", "") for p in parts)
            elif kind == "message" and item.get("role") == "assistant":
                out["text"] = "".join(p.get("text", "") for p in item["content"])
            elif kind in ("function_call", "custom_tool_call"):
                out["arguments"] = item.get("arguments") or item.get("input")
    else:
        for message in body.get("messages") or []:
            if message.get("role") != "assistant":
                continue
            out["reasoning"] = message.get("reasoning_content", out["reasoning"])
            content = message.get("content")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content)
            out["text"] = content
            for call in message.get("tool_calls") or []:
                out["arguments"] = call["function"]["arguments"]
    return out


def change(sent: str, back) -> str:
    """The class of the difference between the string sent and what came back."""
    if back is None:
        return "dropped"
    if back == sent:
        return "identical"
    if back == sent.strip():
        return "outer blank space trimmed"
    if back == sent.rstrip():
        return "trailing blank space trimmed"
    return "rewritten"


def arguments_change(sent: str, back) -> str:
    if back is None:
        return "dropped"
    if isinstance(back, str):
        if back == sent:
            return "identical string"
        value = json.loads(back)
    else:
        value = back
    if value != json.loads(sent):
        return "values changed"
    kept = "kept" if list(value) == list(json.loads(sent)) else "changed"
    form = "re-serialised string" if isinstance(back, str) else "parsed object"
    return f"{form}, key order {kept}"


def more_calls(body: dict) -> dict:
    """What came back of the further calls: the keys added, dropped or reordered and the values changed, by name."""
    sent = {f"toolu_echo{i}": (n, json.loads(a)) for i, (n, a) in enumerate(MORE, 2)}
    out = {}
    for message in body.get("messages") or []:
        content = message.get("content")
        if message.get("role") != "assistant" or not isinstance(content, list):
            continue
        for block in content:
            if block.get("id") not in sent:
                continue
            name, value = sent[block["id"]]
            back = block["input"]
            out[name] = {
                "added": sorted(set(back) - set(value)),
                "dropped": sorted(set(value) - set(back)),
                "changed": sorted(
                    k for k in value if k in back and back[k] != value[k]
                ),
                "key order kept": [k for k in back if k in value] == list(value),
            }
    return out


def classify(agent: str, body: dict) -> dict:
    got = echoed(agent, body)
    return {
        "reasoning": change(THINK, got["reasoning"]),
        "text": change(TEXT, got["text"]),
        "arguments": arguments_change(ARGS[agent], got["arguments"]),
    }


def _events(agent: str, tool: str):
    """The first reply of the scripted session, as the stream events of the agent's API."""
    raw = ARGS[agent]
    if agent == "claude":
        blocks = [
            (
                {"type": "thinking", "thinking": "", "signature": ""},
                [
                    {"type": "thinking_delta", "thinking": THINK},
                    {"type": "signature_delta", "signature": "c2ln"},
                ],
            ),
            (
                {"type": "text", "text": ""},
                [{"type": "text_delta", "text": TEXT}],
            ),
            (
                {"type": "tool_use", "id": "toolu_echo1", "name": tool, "input": {}},
                [{"type": "input_json_delta", "partial_json": raw}],
            ),
        ]
        blocks += [
            (
                {"type": "tool_use", "id": f"toolu_echo{i}", "name": name, "input": {}},
                [{"type": "input_json_delta", "partial_json": extra}],
            )
            for i, (name, extra) in enumerate(MORE, 2)
        ]
        message = {
            "id": "msg_echo",
            "type": "message",
            "role": "assistant",
            "model": "census-model",
            "content": [],
            "stop_reason": None,
            "usage": {"input_tokens": 10, "output_tokens": 1},
        }
        events = [("message_start", {"message": message})]
        for index, (start, deltas) in enumerate(blocks):
            events.append(
                ("content_block_start", {"index": index, "content_block": start})
            )
            events += [
                ("content_block_delta", {"index": index, "delta": d}) for d in deltas
            ]
            events.append(("content_block_stop", {"index": index}))
        events += [
            (
                "message_delta",
                {
                    "delta": {"stop_reason": "tool_use"},
                    "usage": {"output_tokens": 30},
                },
            ),
            ("message_stop", {}),
        ]
        return [(name, {"type": name, **data}) for name, data in events]
    if agent == "codex":
        reasoning = {
            "type": "reasoning",
            "id": "rs_echo",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": THINK}],
            "encrypted_content": None,
        }
        message = {
            "type": "message",
            "id": "msg_echo",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": TEXT, "annotations": []}],
        }
        call = {
            "type": "function_call",
            "id": "fc_echo",
            "call_id": "call_echo1",
            "name": tool,
            "arguments": raw,
            "status": "completed",
        }
        response = {
            "id": "resp_echo",
            "object": "response",
            "status": "completed",
            "model": "census-model",
            "output": [reasoning, message, call],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 30,
                "total_tokens": 40,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 10},
            },
        }
        events = [
            (
                "response.created",
                {"response": {**response, "status": "in_progress", "output": []}},
            )
        ]
        for index, item in enumerate(response["output"]):
            events.append(
                ("response.output_item.added", {"output_index": index, "item": item})
            )
            events.append(
                ("response.output_item.done", {"output_index": index, "item": item})
            )
        events.append(("response.completed", {"response": response}))
        return [(name, {"type": name, **data}) for name, data in events]

    def chunk(delta, finish=None):
        return (
            None,
            {
                "id": "chatcmpl-echo",
                "object": "chat.completion.chunk",
                "model": "census-model",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            },
        )

    return [
        chunk({"role": "assistant", "reasoning_content": THINK}),
        chunk({"content": TEXT}),
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_echo1",
                        "type": "function",
                        "function": {"name": tool, "arguments": raw},
                    }
                ]
            }
        ),
        chunk({}, "tool_calls"),
    ]


def main():
    here = Path(__file__).resolve().parent
    out = Path(sys.argv[1]).resolve()
    agents = sys.argv[2:] or list(ARGS)
    os.environ.setdefault("AGENTIC_SRC", str(here.parent / "agentic"))
    os.environ["CENSUS_OUT"] = str(out / "census")
    sys.path.insert(0, str(here))
    import census
    import census_server

    census.BUILD = out / "work"
    results: dict = {}
    for agent in agents:

        class Echo(census_server.Census):
            agent_name = agent
            sent = False

            def _reply(self, h, body):
                names = self._tool_names(body)
                tool = TOOL[self.agent_name]
                if self.sent or tool not in names:
                    return False
                self.sent = True
                self.sse(h, _events(self.agent_name, tool))
                return True

            def messages(self, h, body):
                return None if self._reply(h, body) else super().messages(h, body)

            def responses(self, h, body):
                return None if self._reply(h, body) else super().responses(h, body)

            def chat(self, h, body):
                return None if self._reply(h, body) else super().chat(h, body)

        census.Census = Echo
        name = f"echo_{agent}"
        census.S[name] = dict(agent=agent, prompt="List the files.", script=[])
        census.run_session(name, timeout=180)
        bodies = [
            r["body"]
            for r in census.load(census.BUILD / "runs" / name)
            if r["method"] == "POST" and r.get("body")
        ]
        after = [b for b in bodies if "echo1" in json.dumps(b)]
        results[agent] = (
            classify(agent, after[0])
            if after
            else {"error": f"no follow-up request ({len(bodies)} posts)"}
        )
        if after and agent == "claude":
            results[agent]["more"] = more_calls(after[0])
        print(agent, json.dumps(results[agent], ensure_ascii=False), flush=True)
    (out / "echo_shapes.json").write_text(json.dumps(results, indent=1))
    return 0 if all("error" not in r for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
