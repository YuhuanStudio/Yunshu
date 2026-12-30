#!/usr/bin/env python3
"""Real-server SDK check of the Gemini, Ollama and Realtime protocols.

    gateway_sdk_real.py --models-dir DIR --pydir PYDIR --server-python PY [--port 18995]

Run it with an interpreter that has the official clients installed (`google-genai`, `ollama`,
`openai`, `websockets`). It starts one multi-model server (the interpreter `--server-python` on
`PYDIR`, models discovered under `--models-dir`: a chat model, a VLM, an embedder, an ASR and a TTS
model), preloads them, then drives every implemented feature of each protocol through its official
SDK. Prints one line per check and `RESULT PASS` only when every check in EXPECTED ran and passed
(a check that did not run is a failure). Needs the GPU: run it through gpuq.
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
import asyncio
import base64
import io
import json
import subprocess
import sys
import time
import traceback
import urllib.request
import wave

RESULTS: dict[str, tuple[bool, str]] = {}

CHAT = "Qwen2.5-3B-Instruct-4bit"
VLM = "Qwen3.5-0.8B-MLX-bf16"
EMBED = "Qwen3-Embedding-0.6B"
ASR = "Qwen3-ASR-1.7B-bf16"
TTS = "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"

EXPECTED = [
    # Gemini (google-genai)
    "gemini: generate_content",
    "gemini: usage details",
    "gemini: stream == non-stream",
    "gemini: system_instruction + stop + seed",
    "gemini: function call AUTO",
    "gemini: function call ANY allowed names",
    "gemini: function response round trip",
    "gemini: json schema output",
    "gemini: enum output",
    "gemini: logprobs",
    "gemini: thinking config accepted",
    "gemini: safety settings accepted",
    "gemini: count_tokens",
    "gemini: models list + get",
    "gemini: embed_content (single, batch, dims)",
    "gemini: hosted tool refused",
    "gemini: error envelope",
    # Ollama (ollama client)
    "ollama: chat",
    "ollama: chat stream",
    "ollama: options + stop",
    "ollama: tools",
    "ollama: format json schema",
    "ollama: generate + system",
    "ollama: generate raw + suffix",
    "ollama: logprobs",
    "ollama: images",
    "ollama: think",
    "ollama: embed + legacy embeddings",
    "ollama: list + show + ps + version",
    "ollama: keep_alive unload + load",
    "ollama: copy + create + delete",
    "ollama: pull existing",
    "ollama: error shapes",
    # Realtime (openai client)
    "realtime: session.created + update",
    "realtime: text turn",
    "realtime: function calling",
    "realtime: item retrieve + delete",
    "realtime: response.cancel",
    "realtime: manual commit transcription",
    "realtime: server vad turn",
    "realtime: audio output",
    "realtime: transcription session",
    "realtime: speed + beta text",
]


def record(name: str, ok: bool, note: str = "") -> None:
    RESULTS[name] = (ok, note)
    print("PASS " if ok else "FAIL ", name, str(note)[:240], flush=True)


def guarded(name: str):
    """Run a check; an exception is that check's failure, not the end of the run."""

    def deco(fn):
        def run(*a, **k):
            try:
                ok, note = fn(*a, **k)
                record(name, bool(ok), note)
            except Exception as exc:  # noqa: BLE001
                record(name, False, f"{type(exc).__name__}: {exc}")
                traceback.print_exc()

        return run

    return deco


def aguarded(name: str):
    def deco(fn):
        async def run(*a, **k):
            try:
                ok, note = await fn(*a, **k)
                record(name, bool(ok), note)
            except Exception as exc:  # noqa: BLE001
                record(name, False, f"{type(exc).__name__}: {exc}")
                traceback.print_exc()

        return run

    return deco


# ── server ──


def serve(pydir: str, py: str, models_dir: str, port: int):
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=pydir,
        YUNSHU_MULTI_MODEL="1",
        YUNSHU_MODELS_DIR=models_dir,
    )
    env.pop("YUNSHU_MODEL", None)
    with open(f"/tmp/gateway_sdk_real_{port}.log", "w") as out:
        p = subprocess.Popen(
            [
                py,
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
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    for _ in range(300):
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


def http(base: str, path: str, body: dict | None = None, timeout: int = 900):
    req = urllib.request.Request(
        base + path,
        json.dumps(body).encode() if body is not None else None,
        {"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read() or b"{}")


def wav_pcm16(wav_bytes: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.readframes(w.getnframes()), w.getframerate()


def resample_24k(pcm: bytes, rate: int) -> bytes:
    if rate == 24000:
        return pcm
    import array

    a = array.array("h")
    a.frombytes(pcm)
    n = int(len(a) * 24000 / rate)
    out = array.array(
        "h", (a[min(int(i * rate / 24000), len(a) - 1)] for i in range(n))
    )
    return out.tobytes()


# ── Gemini ──


def gemini_checks(base: str) -> None:
    from google import genai
    from google.genai import errors, types

    c = genai.Client(
        api_key="local", http_options={"base_url": base, "api_version": "v1beta"}
    )
    cfg = types.GenerateContentConfig(max_output_tokens=32, temperature=0)
    state: dict = {}

    @guarded("gemini: generate_content")
    def _():
        out = c.models.generate_content(
            model=CHAT, contents="Say hello in five words.", config=cfg
        )
        state["text"], state["out"] = out.text, out
        return bool(out.text) and out.candidates[0].finish_reason.name in (
            "STOP",
            "MAX_TOKENS",
        ), out.text

    _()

    @guarded("gemini: usage details")
    def _():
        u = state["out"].usage_metadata
        d = u.prompt_tokens_details or []
        return (
            u.prompt_token_count > 0
            and u.total_token_count >= u.prompt_token_count
            and d
            and d[0].modality.name == "TEXT"
            and d[0].token_count == u.prompt_token_count
        ), str(u)[:200]

    _()

    @guarded("gemini: stream == non-stream")
    def _():
        parts = [
            ch.text or ""
            for ch in c.models.generate_content_stream(
                model=CHAT, contents="Say hello in five words.", config=cfg
            )
        ]
        return "".join(parts) == state["text"], "".join(parts)

    _()

    @guarded("gemini: system_instruction + stop + seed")
    def _():
        out = c.models.generate_content(
            model=CHAT,
            contents="Count: one two three four five six",
            config=types.GenerateContentConfig(
                system_instruction="Repeat the user's words exactly.",
                stop_sequences=["four"],
                seed=7,
                temperature=0,
                max_output_tokens=40,
            ),
        )
        t = out.text or ""
        return "four" not in t and "one" in t.lower(), t

    _()
    weather = types.FunctionDeclaration(
        name="get_weather",
        description="Weather for a city",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
    clock = types.FunctionDeclaration(
        name="get_time",
        description="Current time in a city",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )

    @guarded("gemini: function call AUTO")
    def _():
        call = c.models.generate_content(
            model=CHAT,
            contents="Use the tool to get the weather in Paris.",
            config=types.GenerateContentConfig(
                max_output_tokens=96,
                temperature=0,
                tools=[types.Tool(function_declarations=[weather])],
            ),
        )
        fc = call.function_calls or []
        state["fc"] = fc
        return bool(fc) and fc[0].name == "get_weather" and "city" in (
            fc[0].args or {}
        ), str(fc)

    _()

    @guarded("gemini: function call ANY allowed names")
    def _():
        call = c.models.generate_content(
            model=CHAT,
            contents="What is going on in Paris?",
            config=types.GenerateContentConfig(
                max_output_tokens=96,
                temperature=0,
                tools=[types.Tool(function_declarations=[weather, clock])],
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode="ANY", allowed_function_names=["get_time"]
                    )
                ),
            ),
        )
        fc = call.function_calls or []
        return bool(fc) and all(f.name == "get_time" for f in fc), str(fc)

    _()

    @guarded("gemini: function response round trip")
    def _():
        fc = state["fc"][0]
        out = c.models.generate_content(
            model=CHAT,
            contents=[
                types.Content(
                    role="user", parts=[types.Part(text="Weather in Paris?")]
                ),
                types.Content(role="model", parts=[types.Part(function_call=fc)]),
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name="get_weather", response={"forecast": "sunny, 21C"}
                        )
                    ],
                ),
            ],
            config=types.GenerateContentConfig(
                max_output_tokens=48,
                temperature=0,
                tools=[types.Tool(function_declarations=[weather])],
            ),
        )
        t = (out.text or "").lower()
        return "sunny" in t or "21" in t, t

    _()

    @guarded("gemini: json schema output")
    def _():
        out = c.models.generate_content(
            model=CHAT,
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
        parsed = json.loads(out.text)
        return isinstance(parsed, dict) and isinstance(
            parsed.get("answer"), int
        ), out.text

    _()

    @guarded("gemini: enum output")
    def _():
        out = c.models.generate_content(
            model=CHAT,
            contents="Is the sky blue? Answer yes or no.",
            config=types.GenerateContentConfig(
                max_output_tokens=8,
                temperature=0,
                response_mime_type="text/x.enum",
                response_schema={"type": "STRING", "enum": ["yes", "no"]},
            ),
        )
        return (out.text or "").strip() in ("yes", "no"), out.text

    _()

    @guarded("gemini: logprobs")
    def _():
        out = c.models.generate_content(
            model=CHAT,
            contents="Say hi.",
            config=types.GenerateContentConfig(
                max_output_tokens=8, temperature=0, response_logprobs=True, logprobs=2
            ),
        )
        cand = out.candidates[0]
        lr = cand.logprobs_result
        return (
            lr is not None
            and len(lr.chosen_candidates) > 0
            and len(lr.top_candidates[0].candidates) >= 1
            and isinstance(cand.avg_logprobs, float)
            and cand.avg_logprobs <= 0
        ), f"{len(lr.chosen_candidates)} tokens avg {cand.avg_logprobs}"

    _()

    @guarded("gemini: thinking config accepted")
    def _():
        out = c.models.generate_content(
            model=CHAT,
            contents="Say hi.",
            config=types.GenerateContentConfig(
                max_output_tokens=16,
                temperature=0,
                thinking_config=types.ThinkingConfig(
                    thinking_budget=0, include_thoughts=True
                ),
            ),
        )
        return bool(out.text), out.text

    _()

    @guarded("gemini: safety settings accepted")
    def _():
        out = c.models.generate_content(
            model=CHAT,
            contents="Say hi.",
            config=types.GenerateContentConfig(
                max_output_tokens=16,
                temperature=0,
                safety_settings=[
                    types.SafetySetting(
                        category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"
                    )
                ],
            ),
        )
        return bool(out.text), out.text

    _()

    @guarded("gemini: count_tokens")
    def _():
        n = c.models.count_tokens(model=CHAT, contents="hello there")
        return n.total_tokens > 0, str(n.total_tokens)

    _()

    @guarded("gemini: models list + get")
    def _():
        names = [m.name for m in c.models.list(config={"page_size": 2})]
        m = c.models.get(model=EMBED)
        return (
            f"models/{CHAT}" in names
            and "embedContent" in (m.supported_actions or [])
            and "generateContent" not in (m.supported_actions or []),
            f"{len(names)} models; embed actions {m.supported_actions}",
        )

    _()

    @guarded("gemini: embed_content (single, batch, dims)")
    def _():
        one = c.models.embed_content(model=EMBED, contents="hello world")
        many = c.models.embed_content(
            model=EMBED, contents=["hello", "goodbye", "hello"]
        )
        dim = c.models.embed_content(
            model=EMBED,
            contents="hello world",
            config=types.EmbedContentConfig(output_dimensionality=16),
        )
        v = one.embeddings[0].values
        m = [e.values for e in many.embeddings]
        return (
            len(v) > 16
            and len(m) == 3
            and m[0] == m[2]
            and m[0] != m[1]
            and len(dim.embeddings[0].values) == 16
        ), f"dim {len(v)}, batch {len(m)}, mrl {len(dim.embeddings[0].values)}"

    _()

    @guarded("gemini: hosted tool refused")
    def _():
        try:
            c.models.generate_content(
                model=CHAT,
                contents="x",
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())]
                ),
            )
        except errors.ClientError as e:
            return e.code == 400 and "googleSearch" in str(e), str(e)[:120]
        return False, "accepted"

    _()

    @guarded("gemini: error envelope")
    def _():
        try:
            c.models.generate_content(model="no-such-model", contents="x")
        except errors.APIError as e:
            return e.code in (400, 404) and bool(e.status), f"{e.code} {e.status}"
        return False, "no error"

    _()


# ── Ollama ──


def ollama_checks(base: str, b64_png: str) -> None:
    import ollama

    c = ollama.Client(host=base)
    msgs = [{"role": "user", "content": "Say hello in five words."}]

    @guarded("ollama: chat")
    def _():
        r = c.chat(
            model=CHAT, messages=msgs, options={"temperature": 0, "num_predict": 32}
        )
        return (
            bool(r.message.content)
            and r.done
            and r.done_reason in ("stop", "length")
            and r.eval_count > 0
            and r.prompt_eval_count > 0
            and r.total_duration > 0
        ), r.message.content

    _()

    @guarded("ollama: chat stream")
    def _():
        parts, last = [], None
        for ch in c.chat(
            model=CHAT,
            messages=msgs,
            stream=True,
            options={"temperature": 0, "num_predict": 32},
        ):
            parts.append(ch.message.content or "")
            last = ch
        whole = c.chat(
            model=CHAT, messages=msgs, options={"temperature": 0, "num_predict": 32}
        ).message.content
        return last.done and "".join(parts) == whole, "".join(parts)

    _()

    @guarded("ollama: options + stop")
    def _():
        r = c.chat(
            model=CHAT,
            messages=[
                {"role": "user", "content": "Count: one two three four five six"}
            ],
            options={
                "temperature": 0,
                "seed": 3,
                "num_predict": 40,
                "stop": ["four"],
                "top_k": 20,
                "top_p": 0.9,
                "repeat_penalty": 1.1,
            },
        )
        t = r.message.content or ""
        return "four" not in t and "one" in t.lower(), t

    _()

    @guarded("ollama: tools")
    def _():
        tool = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
        r = c.chat(
            model=CHAT,
            messages=[
                {"role": "user", "content": "Use the tool to get the weather in Paris."}
            ],
            tools=[tool],
            options={"temperature": 0, "num_predict": 96},
        )
        tc = r.message.tool_calls or []
        if not tc:
            return False, str(r.message)
        r2 = c.chat(
            model=CHAT,
            messages=[
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": tc[0].function.name,
                                "arguments": dict(tc[0].function.arguments),
                            }
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_name": tc[0].function.name,
                    "content": "sunny, 21C",
                },
            ],
            tools=[tool],
            options={"temperature": 0, "num_predict": 48},
        )
        t = (r2.message.content or "").lower()
        return tc[0].function.name == "get_weather" and (
            "sunny" in t or "21" in t
        ), f"{tc[0]} -> {t}"

    _()

    @guarded("ollama: format json schema")
    def _():
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
        }
        r = c.chat(
            model=CHAT,
            messages=[
                {
                    "role": "user",
                    "content": "Give a JSON object with key answer and the value 42.",
                }
            ],
            format=schema,
            options={"temperature": 0, "num_predict": 48},
        )
        j = json.loads(r.message.content)
        r2 = c.chat(
            model=CHAT,
            messages=[{"role": "user", "content": "Give a JSON object with one key."}],
            format="json",
            options={"temperature": 0, "num_predict": 48},
        )
        return isinstance(j.get("answer"), int) and isinstance(
            json.loads(r2.message.content), dict
        ), r.message.content

    _()

    @guarded("ollama: generate + system")
    def _():
        r = c.generate(
            model=CHAT,
            prompt="Say hi.",
            system="Answer in one word.",
            options={"temperature": 0, "num_predict": 16},
        )
        parts = "".join(
            x.response
            for x in c.generate(
                model=CHAT,
                prompt="Say hi.",
                system="Answer in one word.",
                stream=True,
                options={"temperature": 0, "num_predict": 16},
            )
        )
        return bool(r.response) and r.done and parts == r.response, r.response

    _()

    @guarded("ollama: generate raw + suffix")
    def _():
        raw = c.generate(
            model=CHAT,
            prompt="The capital of France is",
            raw=True,
            options={"temperature": 0, "num_predict": 8},
        )
        rs = "".join(
            x.response
            for x in c.generate(
                model=CHAT,
                prompt="The capital of France is",
                raw=True,
                stream=True,
                options={"temperature": 0, "num_predict": 8},
            )
        )
        fim = c.generate(
            model=CHAT,
            prompt="def add(a, b):\n    return ",
            suffix="\n",
            options={"temperature": 0, "num_predict": 12},
        )
        return (
            bool(raw.response)
            and rs == raw.response
            and fim.done
            and raw.eval_count > 0,
            f"{raw.response!r} / {fim.response!r}",
        )

    _()

    @guarded("ollama: logprobs")
    def _():
        r = c.chat(
            model=CHAT,
            messages=[{"role": "user", "content": "Say hi."}],
            logprobs=True,
            top_logprobs=2,
            options={"temperature": 0, "num_predict": 8},
        )
        lp = r.logprobs or []
        g = c.generate(
            model=CHAT,
            prompt="Say hi.",
            logprobs=True,
            top_logprobs=2,
            options={"temperature": 0, "num_predict": 8},
        )
        return len(lp) > 0 and lp[0].logprob <= 0 and len(
            lp[0].top_logprobs
        ) >= 1 and len(g.logprobs or []) > 0, f"{len(lp)} tokens"

    _()

    @guarded("ollama: images")
    def _():
        r = c.chat(
            model=VLM,
            messages=[
                {
                    "role": "user",
                    "content": "What is in this image? One word.",
                    "images": [b64_png],
                }
            ],
            options={"temperature": 0, "num_predict": 16},
            think=False,
        )
        return bool(r.message.content), r.message.content

    _()

    @guarded("ollama: think")
    def _():
        r = c.chat(
            model=VLM,
            messages=[{"role": "user", "content": "What is 2+3?"}],
            think=True,
            options={"temperature": 0, "num_predict": 512},
        )
        r0 = c.chat(
            model=VLM,
            messages=[{"role": "user", "content": "What is 2+3?"}],
            think=False,
            options={"temperature": 0, "num_predict": 64},
        )
        return bool(r.message.thinking) and not r0.message.thinking and bool(
            r0.message.content
        ), f"thinking {len(r.message.thinking or '')} chars"

    _()

    @guarded("ollama: embed + legacy embeddings")
    def _():
        e = c.embed(model=EMBED, input=["hello", "goodbye", "hello"])
        d = c.embed(model=EMBED, input="hello", dimensions=16)
        leg = c.embeddings(model=EMBED, prompt="hello")
        return (
            len(e.embeddings) == 3
            and e.embeddings[0] == e.embeddings[2]
            and e.prompt_eval_count > 0
            and len(d.embeddings[0]) == 16
            and len(leg.embedding) == len(e.embeddings[0])
        ), f"dim {len(e.embeddings[0])}"

    _()

    @guarded("ollama: list + show + ps + version")
    def _():
        names = [m.model for m in c.list().models]
        s = c.show(CHAT)
        ps = [m.model for m in c.ps().models]
        v = http(base, "/api/version")["version"]
        return CHAT in names and "completion" in (
            s.capabilities or []
        ) and CHAT in ps and bool(v), f"{len(names)} models, caps {s.capabilities}"

    _()

    @guarded("ollama: keep_alive unload + load")
    def _():
        u = c.chat(model=CHAT, messages=[], keep_alive=0)
        ps_after = [m.model for m in c.ps().models]
        l = c.generate(model=CHAT, prompt="", keep_alive="5m")
        ps_loaded = [m.model for m in c.ps().models]
        return (
            u.done_reason == "unload"
            and CHAT not in ps_after
            and l.done_reason == "load"
            and CHAT in ps_loaded,
            f"{u.done_reason} {ps_after} {l.done_reason}",
        )

    _()

    @guarded("ollama: copy + create + delete")
    def _():
        c.copy(CHAT, "gw-copy")
        c.create(model="gw-create", from_=CHAT)
        names = [m.model for m in c.list().models]
        c.delete("gw-copy")
        c.delete("gw-create")
        gone = [m.model for m in c.list().models]
        return (
            "gw-copy" in names
            and "gw-create" in names
            and "gw-copy" not in gone
            and "gw-create" not in gone
            and CHAT in gone,
            str(names),
        )

    _()

    @guarded("ollama: pull existing")
    def _():
        statuses = [p.status for p in c.pull(CHAT, stream=True)]
        return statuses[-1] == "success", str(statuses)[:120]

    _()

    @guarded("ollama: error shapes")
    def _():
        out = []
        try:
            c.chat(model="no-such-model", messages=msgs)
        except ollama.ResponseError as e:
            out.append(e.status_code)
        try:
            c.show("no-such-model")
        except ollama.ResponseError as e:
            out.append(e.status_code)
        return out == [404, 404], str(out)

    _()


# ── Realtime ──


async def realtime_checks(base: str, wav: bytes) -> None:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key="local", base_url=base + "/v1")
    beta_client = AsyncOpenAI(
        api_key="local",
        base_url=base + "/v1",
        websocket_base_url=base.replace("http", "ws") + "/v1",
    )
    pcm, rate = wav_pcm16(wav)
    pcm24 = resample_24k(pcm, rate)

    async def until(conn, stop, timeout=300.0, collect=None):
        evs = collect if collect is not None else []

        async def go():
            async for ev in conn:
                evs.append(ev)
                if ev.type in stop:
                    return

        await asyncio.wait_for(go(), timeout)
        return evs

    def text_of(evs):
        return "".join(e.delta for e in evs if e.type == "response.output_text.delta")

    @aguarded("realtime: session.created + update")
    async def _():
        async with client.realtime.connect(model=CHAT) as conn:
            first = await conn.recv()
            await conn.session.update(
                session={
                    "type": "realtime",
                    "instructions": "Be brief.",
                    "output_modalities": ["text"],
                }
            )
            evs = await until(conn, {"session.updated"})
            s = evs[-1].session
            return (
                first.type == "session.created" and s.instructions == "Be brief.",
                f"{first.type} {s.type}",
            )

    await _()

    @aguarded("realtime: text turn")
    async def _():
        async with client.realtime.connect(model=CHAT) as conn:
            await conn.session.update(
                session={
                    "type": "realtime",
                    "output_modalities": ["text"],
                    "instructions": "Answer in one short sentence.",
                }
            )
            await conn.conversation.item.create(
                item={
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Say hello."}],
                }
            )
            await conn.response.create()
            evs = await until(conn, {"response.done"})
            types = [e.type for e in evs]
            done = evs[-1].response
            return (
                bool(text_of(evs).strip())
                and "response.output_item.added" in types
                and "response.content_part.done" in types
                and done.status == "completed"
                and done.usage is not None
                and done.usage.total_tokens > 0
            ), text_of(evs)

    await _()

    tool = {
        "type": "function",
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }

    @aguarded("realtime: function calling")
    async def _():
        async with client.realtime.connect(model=CHAT) as conn:
            await conn.session.update(
                session={
                    "type": "realtime",
                    "output_modalities": ["text"],
                    "tools": [tool],
                    "tool_choice": "auto",
                }
            )
            await conn.conversation.item.create(
                item={
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Use the tool to get the weather in Paris.",
                        }
                    ],
                }
            )
            await conn.response.create()
            evs = await until(conn, {"response.done"})
            call = next(
                (o for o in evs[-1].response.output if o.type == "function_call"), None
            )
            if call is None:
                return False, str([e.type for e in evs])
            ok1 = call.name == "get_weather" and "paris" in call.arguments.lower()
            ds = [e for e in evs if e.type == "response.function_call_arguments.delta"]
            await conn.conversation.item.create(
                item={
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": '{"forecast": "sunny, 21C"}',
                }
            )
            await conn.response.create()
            evs2 = await until(conn, {"response.done"})
            t = text_of(evs2).lower()
            return ok1 and bool(ds) and (
                "sunny" in t or "21" in t
            ), f"{call.arguments} -> {t}"

    await _()

    @aguarded("realtime: item retrieve + delete")
    async def _():
        async with client.realtime.connect(model=CHAT) as conn:
            await conn.session.update(
                session={"type": "realtime", "output_modalities": ["text"]}
            )
            await conn.conversation.item.create(
                item={
                    "id": "gw_item_1",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "remember pineapple"}],
                }
            )
            await conn.conversation.item.retrieve(item_id="gw_item_1")
            evs = await until(conn, {"conversation.item.retrieved", "error"})
            got = evs[-1]
            ok = (
                got.type == "conversation.item.retrieved"
                and got.item.id == "gw_item_1"
                and "pineapple" in str(got.item.content)
            )
            await conn.conversation.item.delete(item_id="gw_item_1")
            evs = await until(conn, {"conversation.item.deleted", "error"})
            ok = ok and evs[-1].type == "conversation.item.deleted"
            await conn.conversation.item.retrieve(item_id="gw_item_1")
            evs = await until(conn, {"conversation.item.retrieved", "error"})
            return ok and evs[-1].type == "error", f"{got.type} {evs[-1].type}"

    await _()

    @aguarded("realtime: response.cancel")
    async def _():
        async with client.realtime.connect(model=CHAT) as conn:
            await conn.session.update(
                session={
                    "type": "realtime",
                    "output_modalities": ["text"],
                    "max_output_tokens": 600,
                }
            )
            await conn.conversation.item.create(
                item={
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Write a very long story about a dragon.",
                        }
                    ],
                }
            )
            await conn.response.create()
            evs = await until(conn, {"response.output_text.delta"})
            await conn.response.cancel()
            await until(conn, {"response.done"}, collect=evs)
            done = evs[-1].response
            return done.status == "cancelled", done.status

    await _()

    async def speak(conn, audio: bytes):
        for i in range(0, len(audio), 48000):
            await conn.input_audio_buffer.append(
                audio=base64.b64encode(audio[i : i + 48000]).decode()
            )

    @aguarded("realtime: manual commit transcription")
    async def _():
        async with client.realtime.connect(model=CHAT) as conn:
            await conn.session.update(
                session={
                    "type": "realtime",
                    "output_modalities": ["text"],
                    "audio": {
                        "input": {
                            "turn_detection": None,
                            "transcription": {"model": ASR, "language": "en"},
                        }
                    },
                }
            )
            await speak(conn, pcm24)
            await conn.input_audio_buffer.commit()
            evs = await until(
                conn,
                {
                    "conversation.item.input_audio_transcription.completed",
                    "conversation.item.input_audio_transcription.failed",
                    "error",
                },
            )
            types = [e.type for e in evs]
            done = evs[-1]
            ok = (
                "input_audio_buffer.committed" in types
                and "conversation.item.input_audio_transcription.delta" in types
                and done.type == "conversation.item.input_audio_transcription.completed"
                and "pineapple" in done.transcript.lower()
            )
            return ok, str(types)[:200] + " " + getattr(done, "transcript", "")

    await _()

    @aguarded("realtime: server vad turn")
    async def _():
        async with client.realtime.connect(model=CHAT) as conn:
            await conn.session.update(
                session={
                    "type": "realtime",
                    "output_modalities": ["text"],
                    "instructions": "Answer in one short sentence.",
                    "audio": {
                        "input": {
                            "turn_detection": {
                                "type": "server_vad",
                                "silence_duration_ms": 500,
                                "create_response": True,
                            },
                            "transcription": {"model": ASR},
                        }
                    },
                }
            )
            await speak(conn, pcm24 + b"\x00\x00" * 24000 * 2)
            evs = await until(conn, {"response.done", "error"})
            types = [e.type for e in evs]
            return (
                "input_audio_buffer.speech_started" in types
                and "input_audio_buffer.speech_stopped" in types
                and "input_audio_buffer.committed" in types
                and evs[-1].type == "response.done"
                and evs[-1].response.status == "completed"
            ), str(types)[:240]

    await _()

    @aguarded("realtime: audio output")
    async def _():
        async with client.realtime.connect(model=CHAT) as conn:
            await conn.session.update(
                session={
                    "type": "realtime",
                    "output_modalities": ["audio"],
                    "audio": {"output": {"voice": "alloy"}},
                    "instructions": "Answer in one short sentence.",
                }
            )
            await conn.conversation.item.create(
                item={
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Say hello."}],
                }
            )
            await conn.response.create()
            evs = await until(conn, {"response.done", "error"}, timeout=600)
            audio = b"".join(
                base64.b64decode(e.delta)
                for e in evs
                if e.type == "response.output_audio.delta"
            )
            tr = "".join(
                e.delta
                for e in evs
                if e.type == "response.output_audio_transcript.delta"
            )
            return len(audio) > 10000 and bool(tr) and evs[
                -1
            ].type == "response.done", f"{len(audio)} bytes, transcript {tr!r}"

    await _()

    @aguarded("realtime: transcription session")
    async def _():
        async with client.realtime.connect(
            model=CHAT, extra_query={"intent": "transcription"}
        ) as conn:
            await conn.session.update(
                session={
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "turn_detection": None,
                            "transcription": {"model": ASR},
                        }
                    },
                }
            )
            await speak(conn, pcm24)
            await conn.input_audio_buffer.commit()
            evs = await until(
                conn, {"conversation.item.input_audio_transcription.completed", "error"}
            )
            ok = (
                evs[-1].type == "conversation.item.input_audio_transcription.completed"
                and "pineapple" in evs[-1].transcript.lower()
            )
            await conn.response.create()
            err = await until(conn, {"error", "response.created"})
            return ok and err[-1].type == "error", f"{evs[-1].type} then {err[-1].type}"

    await _()

    @aguarded("realtime: speed + beta text")
    async def _():
        async with client.realtime.connect(model=CHAT) as conn:
            await conn.session.update(
                session={"type": "realtime", "audio": {"output": {"speed": 1.2}}}
            )
            evs = await until(conn, {"session.updated", "error"})
            speed_ok = (
                evs[-1].type == "session.updated"
                and evs[-1].session.audio.output.speed == 1.2
            )
        async with beta_client.beta.realtime.connect(model=CHAT) as conn:
            await conn.session.update(session={"modalities": ["text"]})
            await conn.conversation.item.create(
                item={
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Say hello."}],
                }
            )
            await conn.response.create()
            evs = await until(conn, {"response.done"})
            beta_ok = (
                any(e.type == "response.text.delta" for e in evs)
                and evs[-1].response.status == "completed"
            )
        return speed_ok and beta_ok, f"speed {speed_ok} beta {beta_ok}"

    await _()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--pydir", required=True)
    ap.add_argument("--server-python", required=True)
    ap.add_argument("--port", type=int, default=18995)
    ap.add_argument("--only", default="", help="comma list: gemini,ollama,realtime")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    only = {x for x in a.only.split(",") if x} or {"gemini", "ollama", "realtime"}
    p = serve(a.pydir, a.server_python, a.models_dir, a.port)
    try:
        for mid in (CHAT, VLM, EMBED, ASR, TTS):
            try:
                http(base, "/v1/models/load", {"model": mid})
            except Exception as exc:  # noqa: BLE001
                print("load failed", mid, exc, flush=True)
        # one spoken sentence from the server's own TTS, shared by the voice checks
        req = urllib.request.Request(
            base + "/v1/audio/speech",
            json.dumps(
                {
                    "model": TTS,
                    "input": "The secret word is pineapple.",
                    "voice": "alloy",
                    "response_format": "wav",
                }
            ).encode(),
            {"Content-Type": "application/json"},
        )
        wav = urllib.request.urlopen(req, timeout=900).read()
        # a 16x16 red PNG for the vision check
        import struct
        import zlib

        raw = b"".join(b"\x00" + b"\xff\x00\x00" * 16 for _ in range(16))

        def chunk(t, d):
            c = struct.pack(">I", len(d)) + t + d
            return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b"")
        )
        if "gemini" in only:
            gemini_checks(base)
        if "ollama" in only:
            ollama_checks(base, base64.b64encode(png).decode())
        if "realtime" in only:
            asyncio.run(realtime_checks(base, wav))
    finally:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
    prefixes = tuple(f"{x}:" for x in only)
    missing = [n for n in EXPECTED if n.startswith(prefixes) and n not in RESULTS]
    bad = [n for n, (ok, _) in RESULTS.items() if not ok]
    for n in missing:
        print("FAIL ", n, "did not run", flush=True)
    import importlib.metadata as md

    print(
        "versions",
        {k: md.version(k) for k in ("google-genai", "ollama", "openai")},
        flush=True,
    )
    failed = bad + missing
    print(
        "RESULT",
        ("FAIL " + ", ".join(failed)) if failed else "PASS",
        f"({len(RESULTS) - len(bad)}/{len(EXPECTED) if len(only) == 3 else len(RESULTS)})",
    )
    sys.exit(1 if failed else 0)


main()
