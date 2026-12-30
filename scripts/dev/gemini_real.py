#!/usr/bin/env python3
"""Real-server check of the Gemini API: raw HTTP, the official google-genai SDK and the Gemini CLI.

    gemini_real.py --model DIR --pydir PYDIR --genai-site DIR --gemini-cli BIN [--port 18996]

Starts one server from PYDIR on MODEL, then (1) calls generateContent / streamGenerateContent /
countTokens / models over HTTP, (2) repeats generation and a function call through google-genai
(its site-packages directory is added to the path, it need not be installed in this interpreter),
(3) runs the Gemini CLI headless against the server and records its version. Prints one line per
check and `RESULT PASS` only when every check passed. Run it through gpuq (it loads the model).
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, ok, note))
    print(("PASS " if ok else "FAIL "), name, note[:200], flush=True)


def serve(pydir: str, model: str, port: int):
    env = dict(_hermetic.scrub()[0], PYTHONPATH=pydir, YUNSHU_MODEL=model)
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "--app-dir",
            pydir,
            "yunshu_gateway.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        env=_hermetic.server_env(declared=env),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(600):
        try:
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/v1/models", timeout=2
            ).read()
            return p
        except Exception:
            if p.poll() is not None:
                raise SystemExit("server died on start") from None
            time.sleep(1)
    p.terminate()
    raise SystemExit("server start timeout")


def post(base: str, path: str, body: dict):
    req = urllib.request.Request(
        base + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(req, timeout=300)


def raw_checks(base: str, model: str) -> str:
    body = {
        "contents": [{"role": "user", "parts": [{"text": "Say hello in five words."}]}],
        "generationConfig": {"maxOutputTokens": 32, "temperature": 0},
    }
    one = json.loads(post(base, f"/v1beta/models/{model}:generateContent", body).read())
    cand = one["candidates"][0]
    text = "".join(p.get("text", "") for p in cand["content"]["parts"])
    record(
        "http generateContent",
        bool(text) and cand["finishReason"] in ("STOP", "MAX_TOKENS"),
        text,
    )
    record(
        "http usageMetadata",
        one["usageMetadata"]["promptTokenCount"] > 0
        and one["usageMetadata"]["totalTokenCount"]
        >= one["usageMetadata"]["promptTokenCount"],
        json.dumps(one["usageMetadata"]),
    )
    raw = (
        post(base, f"/v1beta/models/{model}:streamGenerateContent?alt=sse", body)
        .read()
        .decode()
    )
    chunks = [json.loads(b[5:]) for b in raw.split("\r\n\r\n") if b.startswith("data:")]
    streamed = "".join(
        p.get("text", "")
        for c in chunks
        for p in c["candidates"][0]["content"]["parts"]
    )
    record(
        "http stream == non-stream (greedy)",
        streamed == text and "finishReason" in chunks[-1]["candidates"][0],
        streamed,
    )
    n = json.loads(
        post(
            base, f"/v1beta/models/{model}:countTokens", {"contents": body["contents"]}
        ).read()
    )
    record("http countTokens", n.get("totalTokens", 0) > 0, str(n))
    models = json.loads(urllib.request.urlopen(base + "/v1beta/models").read())
    record("http models", bool(models.get("models")), str(models)[:120])
    try:
        post(base, f"/v1beta/models/{model}:generateContent", {})
        record("http error envelope", False, "no error")
    except urllib.error.HTTPError as e:
        err = json.loads(e.read())["error"]
        record(
            "http error envelope",
            e.code == 400 and err["status"] == "INVALID_ARGUMENT",
            str(err),
        )
    return text


def sdk_checks(base: str, model: str, site: str, text: str) -> None:
    sys.path.insert(0, site)
    from google import genai
    from google.genai import types

    record("genai sdk version", True, genai.__version__)
    c = genai.Client(
        api_key="local", http_options={"base_url": base, "api_version": "v1beta"}
    )
    cfg = types.GenerateContentConfig(max_output_tokens=32, temperature=0)
    out = c.models.generate_content(
        model=model, contents="Say hello in five words.", config=cfg
    )
    record("sdk generate_content == http", out.text == text, out.text or "")
    parts = [
        ch.text or ""
        for ch in c.models.generate_content_stream(
            model=model, contents="Say hello in five words.", config=cfg
        )
    ]
    record("sdk stream == non-stream", "".join(parts) == out.text, "".join(parts))
    record(
        "sdk usage_metadata",
        out.usage_metadata.prompt_token_count > 0,
        str(out.usage_metadata),
    )
    weather = types.FunctionDeclaration(
        name="get_weather",
        description="Weather for a city",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
    call = c.models.generate_content(
        model=model,
        contents="Use the tool to get the weather in Paris.",
        config=types.GenerateContentConfig(
            max_output_tokens=96,
            temperature=0,
            tools=[types.Tool(function_declarations=[weather])],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="AUTO")
            ),
        ),
    )
    fc = call.function_calls or []
    record(
        "sdk function call (mode AUTO)",
        bool(fc) and fc[0].name == "get_weather" and "city" in (fc[0].args or {}),
        str(fc),
    )
    js = c.models.generate_content(
        model=model,
        contents="Give a JSON object with key answer and the value 42.",
        config=types.GenerateContentConfig(
            max_output_tokens=48,
            temperature=0,
            response_mime_type="application/json",
            response_schema={
                "type": "object",
                "properties": {"answer": {"type": "integer"}},
                "required": ["answer"],
            },
        ),
    )
    try:
        parsed = json.loads(js.text)
    except Exception:
        parsed = None
    record(
        "sdk json schema output",
        isinstance(parsed, dict) and "answer" in parsed,
        js.text or "",
    )
    total = c.models.count_tokens(model=model, contents="hello there")
    record("sdk count_tokens", total.total_tokens > 0, str(total.total_tokens))


def cli_check(base: str, model: str, cli: str) -> None:
    ver = subprocess.run(
        [cli, "--version"], capture_output=True, text=True
    ).stdout.strip()
    record("gemini cli version", bool(ver), ver)
    home = tempfile.mkdtemp(prefix="gemini-home-")
    os.makedirs(os.path.join(home, ".gemini"))
    with open(os.path.join(home, ".gemini", "settings.json"), "w") as f:
        json.dump({"security": {"auth": {"selectedType": "gemini-api-key"}}}, f)
    env = dict(
        _hermetic.scrub()[0],
        HOME=home,
        GEMINI_API_KEY="local",
        GOOGLE_GEMINI_BASE_URL=base,
        GEMINI_TELEMETRY_ENABLED="false",
        NO_BROWSER="true",
        GEMINI_CLI_TRUST_WORKSPACE="true",
        CI="true",
    )
    try:
        r = subprocess.run(
            [cli, "-m", model, "-p", "Reply with the single word: pong"],
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
            cwd=home,
        )
    except subprocess.TimeoutExpired:
        record("gemini cli headless prompt", False, "timeout")
        return
    out = (r.stdout or "") + (r.stderr or "")
    record(
        "gemini cli headless prompt",
        r.returncode == 0 and "pong" in out.lower(),
        f"rc={r.returncode} {out.strip()[-300:]}",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pydir", required=True)
    ap.add_argument("--genai-site", required=True)
    ap.add_argument("--gemini-cli", required=True)
    ap.add_argument("--port", type=int, default=18996)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    name = os.path.basename(a.model.rstrip("/"))
    p = serve(a.pydir, a.model, a.port)
    try:
        text = raw_checks(base, name)
        for step in (
            lambda: sdk_checks(base, name, a.genai_site, text),
            lambda: cli_check(base, name, a.gemini_cli),
        ):
            try:
                step()
            except Exception as exc:  # noqa: BLE001
                record("step crashed", False, f"{type(exc).__name__}: {exc}")
    finally:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
    bad = [n for n, ok, _ in RESULTS if not ok]
    print(
        "RESULT",
        "FAIL " + ", ".join(bad) if bad else "PASS",
        f"({len(RESULTS) - len(bad)}/{len(RESULTS)})",
    )
    sys.exit(1 if bad else 0)


main()
