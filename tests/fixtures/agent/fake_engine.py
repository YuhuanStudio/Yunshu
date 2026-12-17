"""A scripted OpenAI-compatible engine for the embedded-agent harness tests: no model, no GPU.

It answers ``/v1/chat/completions`` (streamed) like a model that edits a file and runs a command:
turn 1 writes ``hello.txt`` with the harness's own write tool, turn 2 runs ``cat hello.txt`` with its shell tool,
turn 3 says it is done. The tool names are taken from the request's ``tools`` list, so one script drives every
harness that speaks Chat Completions. ``/v1/models`` lists one model. Run: ``python fake_engine.py PORT``.
"""

from __future__ import annotations

import json
import sys
import time

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

MODEL = "fake-agent-model"
WRITE_NAMES = ("write", "write_file", "create_file", "edit", "Write")
SHELL_NAMES = ("bash", "shell", "run_command", "exec_command", "Bash")


def _tool(tools: list[dict], names: tuple[str, ...]) -> dict | None:
    by = {(t.get("function") or {}).get("name"): t["function"] for t in tools}
    for n in names:
        if n in by:
            return by[n]
    return None


def _args(fn: dict, kind: str) -> dict:
    props = (fn.get("parameters") or {}).get("properties") or {}
    out: dict = {}
    if kind == "write":
        for key, val in (
            ("filePath", "hello.txt"),
            ("file_path", "hello.txt"),
            ("path", "hello.txt"),
            ("content", "hello from the fake model\n"),
            ("text", "hello from the fake model\n"),
        ):
            if key in props:
                out[key] = val
    else:
        for key, val in (
            ("command", "cat hello.txt"),
            ("description", "show the file"),
            ("cmd", "cat hello.txt"),
        ):
            if key in props:
                out[key] = val
    return out


def script(body: dict) -> list[dict]:
    msgs = body.get("messages") or []
    tools = body.get("tools") or []
    results = sum(1 for m in msgs if m.get("role") == "tool")
    if results == 0 and (fn := _tool(tools, WRITE_NAMES)):
        return [
            {
                "call": (fn["name"], _args(fn, "write")),
                "text": "I will create hello.txt.",
            }
        ]
    if results == 1 and (fn := _tool(tools, SHELL_NAMES)):
        return [
            {"call": (fn["name"], _args(fn, "shell")), "text": "Now I check the file."}
        ]
    return [{"text": "Done: hello.txt holds the greeting."}]


def make_app() -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    async def models() -> dict:
        return {
            "object": "list",
            "data": [{"id": MODEL, "object": "model", "max_input_tokens": 32768}],
        }

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> StreamingResponse:
        body = await request.json()
        step = script(body)[0]

        def chunk(delta: dict, finish: str | None = None) -> str:
            payload = {
                "id": "chatcmpl-fake",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": MODEL,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return f"data: {json.dumps(payload)}\n\n"

        async def stream():
            yield chunk({"role": "assistant", "content": ""})
            yield chunk({"reasoning_content": "Planning the next step. "})
            for word in step["text"].split(" "):
                yield chunk({"content": word + " "})
            if "call" in step:
                name, args = step["call"]
                yield chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": f"call_{int(time.time() * 1000) % 100000}",
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(args),
                                },
                            }
                        ]
                    }
                )
                yield chunk({}, "tool_calls")
            else:
                yield chunk({}, "stop")
            usage = {
                "id": "chatcmpl-fake",
                "object": "chat.completion.chunk",
                "model": MODEL,
                "choices": [],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                },
            }
            yield f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        make_app(), host="127.0.0.1", port=int(sys.argv[1]), log_level="warning"
    )
