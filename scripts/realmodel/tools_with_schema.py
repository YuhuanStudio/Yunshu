"""Real model: tools + response format together on all four protocols (SPEC-11).

Per protocol 20 requests, half whose prompt needs the tool and half that do not (tool_choice auto, schema set).
Reports the tool-call rate where a tool is needed, the schema-valid rate otherwise, and the count of invalid JSON.
Run through gpuq:  python scripts/realmodel/tools_with_schema.py <model_dir>
"""

from __future__ import annotations

import json
import sys

sys.path.insert(0, ".")
from jsonschema import Draft202012Validator  # noqa: E402
from tests.support.cpu_serve import serve  # noqa: E402

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "confidence": {"type": "integer"}},
    "required": ["answer", "confidence"],
    "additionalProperties": False,
}
CITIES = [
    "Paris",
    "Tokyo",
    "Lima",
    "Oslo",
    "Cairo",
    "Rome",
    "Delhi",
    "Seoul",
    "Quito",
    "Riga",
]
NO_TOOL = [
    "What is 2+2? Answer in the JSON format.",
    "Name the capital of France.",
    "Is water wet? Answer yes or no.",
    "What colour is the sky on a clear day?",
    "Name one prime number.",
    "How many days are in a week?",
    "Name a primary colour.",
    "What is the opposite of hot?",
    "Which planet do we live on?",
    "What is 10 minus 3?",
]
SYSTEM = (
    "You may call get_weather(city) when the user asks about the weather. For any other question answer "
    'directly as JSON {"answer": <string>, "confidence": <integer 0-100>}.'
)


def tool_chat(city):
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather of a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }


def run(client, proto, prompt):
    sch, params = (
        SCHEMA,
        {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
    tool = {"name": "get_weather", "description": "Current weather of a city"}
    if proto == "chat":
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "max_tokens": 120,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                "tools": [
                    {"type": "function", "function": {**tool, "parameters": params}}
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "r", "schema": sch},
                },
            },
        )
        if r.status_code != 200:
            return r.status_code, None, None
        m = r.json()["choices"][0]["message"]
        return 200, bool(m.get("tool_calls")), m.get("content")
    if proto == "responses":
        r = client.post(
            "/v1/responses",
            json={
                "model": "m",
                "max_output_tokens": 120,
                "temperature": 0,
                "instructions": SYSTEM,
                "input": prompt,
                "tools": [{"type": "function", **tool, "parameters": params}],
                "text": {"format": {"type": "json_schema", "name": "r", "schema": sch}},
            },
        )
        if r.status_code != 200:
            return r.status_code, None, None
        out = r.json()["output"]
        txt = "".join(
            c.get("text", "")
            for o in out
            if o["type"] == "message"
            for c in o["content"]
        )
        return 200, any(o["type"] == "function_call" for o in out), txt
    if proto == "anthropic":
        r = client.post(
            "/v1/messages",
            json={
                "model": "m",
                "max_tokens": 120,
                "temperature": 0,
                "system": SYSTEM,
                "messages": [{"role": "user", "content": prompt}],
                "tools": [{**tool, "input_schema": params}],
                "output_config": {"format": {"type": "json_schema", "schema": sch}},
            },
        )
        if r.status_code != 200:
            return r.status_code, None, None
        c = r.json()["content"]
        return (
            200,
            any(b["type"] == "tool_use" for b in c),
            "".join(b.get("text", "") for b in c if b["type"] == "text"),
        )
    r = client.post(
        "/v1beta/models/m:generateContent",
        json={
            "systemInstruction": {"parts": [{"text": SYSTEM}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "tools": [{"functionDeclarations": [{**tool, "parameters": params}]}],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 120,
                "responseMimeType": "application/json",
                "responseSchema": sch,
            },
        },
    )
    if r.status_code != 200:
        return r.status_code, None, None
    parts = r.json()["candidates"][0]["content"]["parts"]
    return (
        200,
        any("functionCall" in p for p in parts),
        "".join(p.get("text", "") for p in parts),
    )


def main(model):
    v = Draft202012Validator(SCHEMA)
    report = {}
    with serve(model) as (client, _engine):
        for proto in ("chat", "responses", "anthropic", "gemini"):
            need = [f"What is the weather in {c} right now?" for c in CITIES]
            hit = ok = bad = err = 0
            for p in need:
                st, call, txt = run(client, proto, p)
                err += st != 200
                hit += bool(call)
                if st == 200 and not call:
                    bad += not _valid_json(txt)
            for p in NO_TOOL:
                st, call, txt = run(client, proto, p)
                err += st != 200
                if st == 200 and not call:
                    try:
                        v.validate(json.loads(txt))
                        ok += 1
                    except Exception:
                        bad += 1
            report[proto] = {
                "tool_call_rate_where_needed": f"{hit}/10",
                "schema_valid_where_not": f"{ok}/10",
                "invalid_json_or_schema": bad,
                "http_errors": err,
            }
            print(proto, report[proto], flush=True)
    print(json.dumps(report, indent=1))
    return (
        0
        if all(
            r["invalid_json_or_schema"] == 0 and r["http_errors"] == 0
            for r in report.values()
        )
        else 1
    )


def _valid_json(txt):
    try:
        json.loads(txt)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
