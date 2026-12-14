"""Real-model check of SPEC-48 on one served model (run through gpuq, never directly).

Starts one single-model server on a port in 18990-18999, then asks the question the console user asked
(「查詢今日台北天氣」) through the server-side web search of every API, and a PDF question through every API:

    chat        web_search_options                      stream and non-stream
    responses   tools=[{"type": "web_search"}]          non-stream
    messages    tools=[{"type": "web_search_20250305"}] non-stream
    PDF         a one-page PDF holding a code word: chat file part, responses input_file, messages document

Fails closed: a search that did not run, no citation, an answer without a temperature, a PDF answer without the code
word is a failure. Every step runs and is recorded; the exit code is nonzero when any failed. Every result (answer text, annotations, timings) goes to
``--out``. The server is killed with kill -9 on every exit path.

    gpuq submit --label s48-e2e --mem-gb 14 -- python scripts/research/s48_e2e.py --model <path> --out <json>
"""

from __future__ import annotations

import argparse
import atexit
import base64
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CODE_WORD = "BLUEBERRY-4417"
QUESTION = "查詢今日台北天氣"
# Responses and Gemini leave thinking to the model's template (Messages and the chat steps switch it off): r7 spent all 700
# tokens thinking and answered with nothing. The budget covers thinking and the answer.
THINKING_BUDGET = 4000
TEMPERATURE = re.compile(r"\d+\s*(?:°|℃|度|°C|C\b)")


def isolated_env(home: str, pythonpath: str) -> dict:
    """The test server's environment: its own HOME (no stored API keys, config or caches of the machine), no inherited
    YUNSHU_* settings, authentication off (a throwaway server on a loopback port)."""
    Path(home).mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("YUNSHU_")}
    env.update(HOME=home, YUNSHU_AUTH_DISABLED="1", PYTHONPATH=pythonpath)
    return env


def make_pdf(word: str = CODE_WORD) -> bytes:
    """A one-page PDF whose text layer holds ``word``."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 14 Tf 20 200 Td (The code word is {word}) Tj ET".encode())
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
        }
    )
    page[NameObject("/Contents")] = writer._add_object(stream)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def sse_events(text: str) -> list:
    out: list = []
    for block in text.split("\n\n"):
        for line in block.split("\n"):
            if line.startswith("data:"):
                raw = line[5:].strip()
                out.append("[DONE]" if raw == "[DONE]" else json.loads(raw))
    return out


def chat_stream_summary(events: list) -> dict:
    """Content, citations and search progress of a chat stream."""
    content, ann, search = "", [], []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        if "x_yunshu" in ev and (ev["x_yunshu"] or {}).get("web_search"):
            search.append(ev["x_yunshu"]["web_search"])
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            content += d.get("content") or ""
            ann += d.get("annotations") or []
    return {"content": content, "annotations": ann, "search": search}


def is_weather_url(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return any(
        host == h or host.endswith("." + h) for h in ("wttr.in", "open-meteo.com")
    )


def read_trace(path: str, start: int = 0) -> list:
    """The search calls recorded by s48_search_trace.py after line ``start``."""
    try:
        lines = Path(path).read_text().splitlines()[start:]
    except FileNotFoundError:
        return []
    return [json.loads(x) for x in lines if x.strip()]


def judge_search(
    answer: str,
    citations: int,
    searched: bool,
    calls: list | None = None,
    stop: str | None = None,
) -> str | None:
    """None when the answer is a real search answer, else the reason it is not. ``calls`` is the step's search trace
    (None: not recorded); a weather question whose searches got no weather-provider row is its own failure."""
    if not searched:
        return "no web search ran"
    if not answer.strip() and stop:
        return f"empty answer, the response says it stopped: {stop}"
    if calls is not None and not any(c.get("weather_row") for c in calls):
        return "no weather provider row for a weather question"
    if citations == 0:
        return "no citation in the reply"
    if not TEMPERATURE.search(answer):
        return "the answer carries no temperature"
    return None


def judge_pdf(answer: str) -> str | None:
    return None if CODE_WORD in answer else f"the answer does not contain {CODE_WORD}"


class Api:
    def __init__(self, port: int) -> None:
        self.base = f"http://127.0.0.1:{port}"

    def post(self, path: str, body: dict, timeout: float = 600):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read().decode(), time.time() - t0
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(), time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18993)
    args = ap.parse_args()
    if not 18990 <= args.port <= 18999:
        print("port must be in 18990-18999")
        return 2
    env = isolated_env(
        str(Path("s48-e2e-home").resolve()),
        str(Path(__file__).resolve().parents[2] / "python"),
    )
    log = open("s48-e2e-server.log", "w")  # noqa: SIM115 - held for the server lifetime
    trace = str(Path("s48-search-trace.jsonl").resolve())
    Path(trace).unlink(missing_ok=True)
    env["S48_SEARCH_TRACE"] = trace
    server = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).with_name("s48_search_trace.py")),
            "serve",
            "-m",
            args.model,
            "-p",
            str(args.port),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
    )

    def stop(*_a: object) -> None:
        if server.poll() is None:
            os.kill(server.pid, signal.SIGKILL)

    atexit.register(stop)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: (stop(), os._exit(130)))
    api = Api(args.port)
    for _ in range(300):
        if server.poll() is not None:
            print("server died:\n" + Path("s48-e2e-server.log").read_text()[-2000:])
            return 3
        try:
            if urllib.request.urlopen(api.base + "/health", timeout=2).status == 200:
                break
        except Exception:
            time.sleep(1)
    else:
        print("server did not become healthy")
        return 3
    results: dict = {}
    model = Path(args.model).name
    pdf = "data:application/pdf;base64," + base64.b64encode(make_pdf()).decode()
    pdf_b64 = pdf.split(",", 1)[1]
    common = {"model": model, "max_tokens": 700}

    def finish(name: str, reason: str | None, **detail) -> int | None:
        results[name] = {"ok": reason is None, "reason": reason, **detail}
        print(f"{name}: {'OK' if reason is None else 'FAIL ' + reason}", flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1))
        return None if reason is None else 1

    def mark() -> int:
        return len(read_trace(trace))

    def chat(name: str, stream: bool):
        first = mark()
        body = {
            **common,
            "enable_thinking": False,
            "messages": [{"role": "user", "content": QUESTION}],
            "web_search_options": {
                "user_location": {
                    "type": "approximate",
                    "approximate": {"country": "TW", "city": "Taipei"},
                }
            },
            "stream": stream,
        }
        st, text, secs = api.post("/v1/chat/completions", body)
        if st != 200:
            return finish(name, f"HTTP {st}: {text[:200]}")
        if stream:
            s = chat_stream_summary(sse_events(text))
            answer, cites, searched = (
                s["content"],
                len(s["annotations"]),
                bool(s["search"]),
            )
        else:
            msg = json.loads(text)["choices"][0]["message"]
            answer, cites = msg.get("content") or "", len(msg.get("annotations") or [])
            searched = bool((json.loads(text).get("x_yunshu") or {}).get("web_search"))
        return finish(
            name,
            judge_search(answer, cites, searched, read_trace(trace, first)),
            answer=answer,
            citations=cites,
            secs=round(secs, 1),
            searches=read_trace(trace, first),
        )

    def responses_search():
        body = {
            **common,
            "model": model,
            "input": QUESTION,
            "tools": [{"type": "web_search"}],
            "max_output_tokens": THINKING_BUDGET,
            "store": False,
        }
        body.pop("max_tokens")
        first = mark()
        st, text, secs = api.post("/v1/responses", body)
        if st != 200:
            return finish("responses_search", f"HTTP {st}: {text[:200]}")
        resp = json.loads(text)
        out = resp["output"]
        stop = (
            (resp.get("incomplete_details") or {}).get("reason")
            if resp.get("status") != "completed"
            else None
        )
        msgs = [
            p
            for i in out
            if i["type"] == "message"
            for p in i["content"]
            if p["type"] == "output_text"
        ]
        answer = "\n".join(p["text"] for p in msgs)
        cites = sum(len(p.get("annotations") or []) for p in msgs)
        searched = any(i["type"] == "web_search_call" for i in out)
        return finish(
            "responses_search",
            judge_search(answer, cites, searched, read_trace(trace, first), stop),
            answer=answer,
            citations=cites,
            status=resp.get("status"),
            usage=resp.get("usage"),
            secs=round(secs, 1),
            searches=read_trace(trace, first),
        )

    def messages_search():
        first = mark()
        body = {
            **common,
            "messages": [{"role": "user", "content": QUESTION}],
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        }
        st, text, secs = api.post("/v1/messages", body)
        if st != 200:
            return finish("messages_search", f"HTTP {st}: {text[:200]}")
        blocks = json.loads(text)["content"]
        answer = "".join(b.get("text", "") for b in blocks if b["type"] == "text")
        cites = sum(
            len(b.get("citations") or []) for b in blocks if b["type"] == "text"
        )
        searched = any(b["type"] == "server_tool_use" for b in blocks)
        return finish(
            "messages_search",
            judge_search(answer, cites, searched, read_trace(trace, first)),
            answer=answer,
            citations=cites,
            secs=round(secs, 1),
            searches=read_trace(trace, first),
        )

    ask = (
        "What is the code word in the attached document? Reply with the code word only."
    )

    def pdf_chat():
        body = {
            **common,
            "enable_thinking": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ask},
                        {
                            "type": "file",
                            "file": {"filename": "doc.pdf", "file_data": pdf},
                        },
                    ],
                }
            ],
        }
        st, text, secs = api.post("/v1/chat/completions", body)
        if st != 200:
            return finish("pdf_chat", f"HTTP {st}: {text[:200]}")
        answer = json.loads(text)["choices"][0]["message"].get("content") or ""
        return finish("pdf_chat", judge_pdf(answer), answer=answer, secs=round(secs, 1))

    def pdf_responses():
        body = {
            "model": model,
            "max_output_tokens": 700,
            "store": False,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": ask},
                        {"type": "input_file", "filename": "doc.pdf", "file_data": pdf},
                    ],
                }
            ],
        }
        st, text, secs = api.post("/v1/responses", body)
        if st != 200:
            return finish("pdf_responses", f"HTTP {st}: {text[:200]}")
        out = json.loads(text)["output"]
        answer = "\n".join(
            p["text"]
            for i in out
            if i["type"] == "message"
            for p in i["content"]
            if p["type"] == "output_text"
        )
        return finish(
            "pdf_responses", judge_pdf(answer), answer=answer, secs=round(secs, 1)
        )

    def pdf_messages():
        body = {
            **common,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": pdf_b64,
                            },
                        },
                        {"type": "text", "text": ask},
                    ],
                }
            ],
        }
        st, text, secs = api.post("/v1/messages", body)
        if st != 200:
            return finish("pdf_messages", f"HTTP {st}: {text[:200]}")
        answer = "".join(
            b.get("text", "")
            for b in json.loads(text)["content"]
            if b["type"] == "text"
        )
        return finish(
            "pdf_messages", judge_pdf(answer), answer=answer, secs=round(secs, 1)
        )

    def gemini_search():
        first = mark()
        body = {
            "contents": [{"role": "user", "parts": [{"text": QUESTION}]}],
            "tools": [{"googleSearch": {}}],
            "generationConfig": {"maxOutputTokens": THINKING_BUDGET},
        }
        st, text, secs = api.post(f"/v1beta/models/{model}:generateContent", body)
        if st != 200:
            return finish("gemini_search", f"HTTP {st}: {text[:200]}")
        cand = json.loads(text)["candidates"][0]
        answer = "".join(p.get("text", "") for p in cand["content"]["parts"])
        meta = cand.get("groundingMetadata") or {}
        stop = cand.get("finishReason") if cand.get("finishReason") != "STOP" else None
        cites = len(meta.get("groundingChunks") or [])
        return finish(
            "gemini_search",
            judge_search(
                answer,
                cites,
                bool(meta.get("webSearchQueries")),
                read_trace(trace, first),
                stop,
            ),
            answer=answer,
            citations=cites,
            secs=round(secs, 1),
            searches=read_trace(trace, first),
        )

    def ollama_search():
        first = mark()
        st, text, secs = api.post(
            "/api/web_search", {"query": QUESTION, "max_results": 5}
        )
        if st != 200:
            return finish("ollama_web_search", f"HTTP {st}: {text[:200]}")
        rows = json.loads(text).get("results") or []
        reason = None
        if not rows:
            reason = "no results"
        elif not any(is_weather_url(r.get("url", "")) for r in rows):
            reason = "no weather provider row for a weather question"
        elif not TEMPERATURE.search(" ".join(r.get("content", "") for r in rows)):
            reason = "no row carries a temperature"
        return finish(
            "ollama_web_search",
            reason,
            urls=[r.get("url") for r in rows],
            secs=round(secs, 1),
            searches=read_trace(trace, first),
        )

    steps = [
        lambda: chat("chat_search_nonstream", False),
        lambda: chat("chat_search_stream", True),
        responses_search,
        messages_search,
        gemini_search,
        ollama_search,
        pdf_chat,
        pdf_responses,
        pdf_messages,
    ]
    failed = 0
    for i, step in enumerate(steps):
        try:
            failed += step() is not None
        except Exception as exc:  # one broken step must not hide the others
            failed += 1
            finish(f"step_{i}", f"{type(exc).__name__}: {exc}")
    if failed:
        print(f"{failed} of {len(steps)} checks failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
