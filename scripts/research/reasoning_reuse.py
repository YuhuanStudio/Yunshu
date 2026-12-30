"""Does a tool turn replayed without its reasoning reuse the reply's cache? Real server, B-198.

Usage: reasoning_reuse.py MODEL_DIR. For chat, Messages and Responses: turn 1 calls a tool after
thinking; turn 2 replays it without the reasoning (restored by the gateway), and a control replays
it with the field present and empty (left alone). Exit 1 unless the restored turn reuses more."""

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

PORT = 18994
BASE = f"http://127.0.0.1:{PORT}"
SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
}
ASK = "Think briefly about which directory to list, then call the ls tool once."


def system(tag):
    """A long unique prefix, so each variant has its own cache entry."""
    return f"Session {tag}. " + " ".join(
        f"Rule {n}: be exact and brief." for n in range(120)
    )


def post(path, body):
    req = urllib.request.Request(
        BASE + path, json.dumps(body).encode(), {"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def chat(model, tag, control):
    tools = [{"type": "function", "function": {"name": "ls", "parameters": SCHEMA}}]
    messages = [
        {"role": "system", "content": system(tag)},
        {"role": "user", "content": ASK},
    ]
    body = {
        "model": model,
        "tools": tools,
        "max_tokens": 900,
        "enable_thinking": True,
        "tool_choice": "required",
    }
    first = post("/v1/chat/completions", {**body, "messages": messages})
    reply = first["choices"][0]["message"]
    calls = reply["tool_calls"]
    turn = {"role": "assistant", "content": reply.get("content"), "tool_calls": calls}
    if control:
        turn["reasoning_content"] = ""
    messages += [
        turn,
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": "a.txt"},
    ]
    usage = post(
        "/v1/chat/completions", {**body, "messages": messages, "max_tokens": 4}
    )["usage"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return len(reply.get("reasoning_content") or ""), cached, usage["prompt_tokens"]


def messages_api(model, tag, control):
    body = {
        "model": model,
        "system": system(tag),
        "tools": [{"name": "ls", "input_schema": SCHEMA}],
        "max_tokens": 2048,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "tool_choice": {"type": "any"},
    }
    history = [{"role": "user", "content": ASK}]
    reply = post("/v1/messages", {**body, "messages": history})["content"]
    [use] = [b for b in reply if b["type"] == "tool_use"][:1]
    thought = "".join(b.get("thinking", "") for b in reply if b["type"] == "thinking")
    content = [b for b in reply if b["type"] != "thinking" and b.get("text", "x")]
    if control:
        content = [{"type": "thinking", "thinking": "", "signature": ""}, *content]
    result = {"type": "tool_result", "tool_use_id": use["id"], "content": "a.txt"}
    history += [
        {"role": "assistant", "content": content},
        {"role": "user", "content": [result]},
    ]
    u = post("/v1/messages", {**body, "messages": history})["usage"]
    cached = u.get("cache_read_input_tokens") or 0
    total = u["input_tokens"] + cached + (u.get("cache_creation_input_tokens") or 0)
    return len(thought), cached, total


def responses(model, tag, control):
    body = {
        "model": model,
        "instructions": system(tag),
        "tools": [{"type": "function", "name": "ls", "parameters": SCHEMA}],
        "max_output_tokens": 900,
        "store": False,
        "enable_thinking": True,
        "tool_choice": "required",
    }
    history = [{"role": "user", "content": ASK}]
    out = post("/v1/responses", {**body, "input": history})["output"]
    thought = "".join(
        s["text"]
        for i in out
        if i["type"] == "reasoning"
        for s in i.get("summary") or []
    )
    replay = [i for i in out if i["type"] != "reasoning"]
    call = next(i for i in replay if i["type"] == "function_call")
    if control:
        replay = [{"type": "reasoning", "summary": []}, *replay]
    history += [
        *replay,
        {"type": "function_call_output", "call_id": call["call_id"], "output": "a"},
    ]
    u = post("/v1/responses", {**body, "input": history, "max_output_tokens": 16})[
        "usage"
    ]
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
    return len(thought), cached, u["input_tokens"]


DIALECTS = (("chat", chat), ("messages", messages_api), ("responses", responses))


def verdict(restored, control):
    """True when the restored turn reused more of the prompt than the control."""
    return restored[0] > 0 and restored[1] > control[1]


def main():
    home = tempfile.mkdtemp()
    log = os.path.join(home, "server.log")
    env = {
        **_hermetic.scrub()[0],
        "YUNSHU_MODEL": sys.argv[1],
        "PYTHONPATH": "python",
        "HOME": home,
    }
    with open(log, "w") as sink:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "--app-dir", "python",
             "yunshu_gateway.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
            env=_hermetic.server_env(declared=env), stdout=sink, stderr=subprocess.STDOUT,
        )  # fmt: skip
    try:
        name = None
        for _ in range(300):
            if server.poll() is not None:
                break
            try:
                with urllib.request.urlopen(BASE + "/v1/models", timeout=2) as r:
                    name = json.load(r)["data"][0]["id"]
                break
            except OSError:
                time.sleep(1)
        if name is None:
            with open(log) as f:
                print(f"FAIL server did not start\n{f.read()[-3000:]}")
            return 1
        failed = 0
        for label, run in DIALECTS:
            try:
                restored = run(name, f"{label}-restored", False)
                control = run(name, f"{label}-control", True)
                ok = verdict(restored, control)
                failed += not ok
                print(
                    f"{'PASS' if ok else 'FAIL'} {label}: (reasoning chars, cached, prompt) "
                    f"restored {restored} control {control}",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL {label}: {e!r}", flush=True)
        return 1 if failed else 0
    finally:
        server.kill()
        server.wait()


if __name__ == "__main__":
    sys.exit(main())
