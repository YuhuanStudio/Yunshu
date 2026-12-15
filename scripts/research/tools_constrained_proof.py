"""Constrained-decoding proof on a real server, through gpuq only (MS-054).

Per arm (YUNSHU_JUMP_FORWARD off / on) one server: N sampled JSON-schema requests (every reply must parse and
validate), tool calls whose schema has required parameters (tool_choice required; every call must carry them),
and greedy / seeded replies whose digests must match across the two arms (jump-forward on == off).
Ends with a `complete` row only when every check held.
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

import jsonschema

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {
            "type": "string",
            "minLength": 1,
            "maxLength": 120,
        },  # free text is bounded: seed 2 ran a title to the token limit on the 27B (both arms alike)
        "count": {"type": "integer", "minimum": 0, "maximum": 99},
        "tags": {
            "type": "array",
            "items": {"type": "string", "maxLength": 40},
            "maxItems": 4,
        },
        "kind": {"enum": ["a", "b", "c"]},
        "nested": {
            "type": "object",
            # a bare number has an unbounded fraction: seed 2 looped 98.7654321098... to the token limit on the 27B
            # (llguidance accepts any digit count and the OpenAI spec does not bound precision), so the proof bounds it
            "properties": {
                "ok": {"type": "boolean"},
                "score": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1000,
                    "multipleOf": 0.01,
                },
            },
            "required": ["ok"],
            "additionalProperties": False,
        },
    },
    "required": ["title", "count", "kind"],
    "additionalProperties": False,
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                    "background": {"type": "boolean"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                    "mode": {"enum": ["one", "all"]},
                },
                "required": ["path", "old", "new"],
            },
        },
    },
]
TOPICS = [
    "a trip to Lisbon",
    "a database migration",
    "the water cycle",
    "a chess opening",
    "a bakery menu",
    "a rocket launch",
    "a bug in a parser",
    "a mountain hike",
    "a library catalogue",
    "a jazz quartet",
    "a tax form",
    "a weather report",
]


def post(url, body, timeout=600):
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def schema_body(i, *, temperature, seed=None):
    body = dict(
        model="m",
        messages=[
            {
                "role": "user",
                "content": f"Describe {TOPICS[i % len(TOPICS)]} (case {i}) as the JSON object.",
            }
        ],
        max_tokens=1200,  # the 27B writes long free-text fields; a 400-token cut made valid output truncated JSON
        temperature=temperature,
        chat_template_kwargs={"enable_thinking": False},
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "x", "schema": SCHEMA, "strict": True},
        },
    )
    if seed is not None:
        body["seed"] = seed
    return body


def tool_body(i):
    asks = [
        "List the files in /tmp.",
        "Replace foo with bar in src/main.py.",
        "Show disk usage.",
        "Change 'x = 1' to 'x = 2' in conf.py.",
        "Run the tests in the background with a 60 s timeout.",
    ]
    return dict(
        model="m",
        messages=[{"role": "user", "content": asks[i % len(asks)]}],
        max_tokens=400,
        temperature=0.7,
        seed=i,
        tools=TOOLS,
        tool_choice="required",
        chat_template_kwargs={"enable_thinking": False},
    )


def check_tool_call(reply):
    msg = reply["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    if not calls:
        return "no tool call"
    for call in calls:
        fn = call["function"]
        spec = next(
            (t["function"] for t in TOOLS if t["function"]["name"] == fn["name"]), None
        )
        if spec is None:
            return f"unknown tool {fn['name']}"
        try:
            args = json.loads(fn["arguments"])
            jsonschema.validate(args, spec["parameters"])
        except Exception as exc:  # noqa: BLE001 - reported as a failure row
            return f"{fn['name']}: {str(exc)[:120]}"
    return ""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--tool-n", type=int, default=20)
    p.add_argument(
        "--only-schema",
        type=int,
        nargs="*",
        help="run only these schema indices (capture mode: no greedy/tool phases, no identity check)",
    )
    p.add_argument(
        "--expect-draft",
        action="store_true",
        help="fail when no constrained row drafts",
    )
    a = p.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))
    import tfbench as t

    t.YUNSHU_SRC = str(a.src)
    t.OUT = a.out.parent / (a.out.stem + "-servers")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    digests: dict[str, dict[str, str]] = {"off": {}, "on": {}}
    failures: list[str] = []
    with a.out.open("x") as output:

        def write(row):
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(json.dumps(row), flush=True)

        for arm, flag in (("off", "0"), ("on", "1")):
            env = dict(
                YUNSHU_JUMP_FORWARD=flag,
                YUNSHU_APC_DISK="0",
                YUNSHU_APC_MEMORY_GB="0",
                YUNSHU_NEXT_TURN_PREFILL="off",
                YUNSHU_CONSOLE="0",
            )
            server = t.Srv("yunshu", env, f"tools-{arm}", model=a.model)
            try:
                bad = 0
                for i in a.only_schema if a.only_schema is not None else range(a.n):
                    reply = post(server.url, schema_body(i, temperature=0.8, seed=i))
                    choice = reply["choices"][0]
                    try:
                        jsonschema.validate(
                            json.loads(choice["message"]["content"]), SCHEMA
                        )
                    except Exception as exc:  # noqa: BLE001
                        bad += 1
                        failures.append(
                            f"{arm} schema {i}: {choice['finish_reason']} {str(exc)[:100]}"
                        )
                        write(
                            dict(
                                phase="failed_case",
                                arm=arm,
                                kind="schema",
                                index=i,
                                finish_reason=choice["finish_reason"],
                                usage=reply.get("usage"),
                                raw=choice["message"].get("content"),
                            )
                        )
                    digests[arm][f"seeded{i}"] = hashlib.sha256(
                        choice["message"]["content"].encode()
                    ).hexdigest()
                write(dict(phase="schema", arm=arm, n=a.n, invalid=bad))
                if a.only_schema is not None:
                    continue
                for i in range(6):
                    reply = post(server.url, schema_body(i, temperature=0.0))
                    digests[arm][f"greedy{i}"] = hashlib.sha256(
                        reply["choices"][0]["message"]["content"].encode()
                    ).hexdigest()
                badt = 0
                for i in range(a.tool_n):
                    reply = post(server.url, tool_body(i))
                    why = check_tool_call(reply)
                    if why:
                        badt += 1
                        write(
                            dict(
                                phase="failed_case",
                                arm=arm,
                                kind="tool",
                                index=i,
                                finish_reason=reply["choices"][0]["finish_reason"],
                                message=reply["choices"][0]["message"],
                            )
                        )
                        failures.append(f"{arm} tool {i}: {why}")
                write(dict(phase="tools", arm=arm, n=a.tool_n, invalid=badt))
                log = server.log.read_bytes().decode(errors="replace")
                plain = log.count("engaged without drafting")
                rows = re.findall(r"row: \d+ rounds, ([0-9.]+) tokens/round", log)
                drafted = sum(float(x) > 1.05 for x in rows)
                write(
                    dict(
                        phase="log",
                        arm=arm,
                        forced_window="Round driver forced window engaged:" in log,
                        plain_rows=plain,
                        rows=len(rows),
                        rows_above_1_token_per_round=drafted,
                        mean_tokens_per_round=round(
                            sum(map(float, rows)) / max(len(rows), 1), 3
                        ),
                    )
                )
                if a.expect_draft and (plain == a.n + 6 + a.tool_n or not drafted):
                    failures.append(f"{arm}: constrained rows never drafted")
            finally:
                server.kill()
                shutil.rmtree(server.home, ignore_errors=True)
        diff = (
            []
            if a.only_schema is not None
            else [
                k for k in digests["off"] if digests["off"][k] != digests["on"].get(k)
            ]
        )
        write(dict(phase="identity", compared=len(digests["off"]), differing=diff))
        if diff:
            failures.append(f"jump-forward on != off: {diff[:5]}")
        write(dict(complete=True, success=not failures, failures=failures[:20]))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
