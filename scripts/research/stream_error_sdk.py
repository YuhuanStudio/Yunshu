"""SPEC-71 real-use evidence: the official openai and anthropic SDKs against a real HTTP socket of the gateway app, each
stream failing after the 200 header went out. Every case must surface as the SDK's own error (APIError / error event), never a
JSON parse failure or a silent truncation. Usage (through gpuq, port 18990-18999):

    python scripts/research/stream_error_sdk.py --port 18990

The engine is the fault harness's scripted engine (no weights): the subject is the gateway's stream error frames."""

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
import sys
import threading
import time

SECRET = "secret detail /srv/private/model.safetensors"


def verdict(name: str, ok: bool, detail: str) -> dict:
    return {"case": name, "ok": ok, "detail": detail}


def _expected(exc: BaseException, base: type, auth: type, markers) -> tuple[bool, str]:
    """Fail closed: the SDK's own API error, not an authentication failure, carrying one of the expected markers, no secret."""
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    ok = (
        isinstance(exc, base)
        and not isinstance(exc, auth)
        and "401" not in text
        and any(m in low for m in markers)
        and SECRET not in text
    )
    return ok, text


MARKERS = ("internal server error", "memory")


def classify_openai_failure(exc: BaseException) -> tuple[bool, str]:
    import openai

    return _expected(exc, openai.APIError, openai.AuthenticationError, MARKERS)


def classify_anthropic_failure(exc: BaseException) -> tuple[bool, str]:
    import anthropic

    return _expected(exc, anthropic.APIError, anthropic.AuthenticationError, MARKERS)


def serve(app, port: int):
    _hermetic.scrub(in_place=True)
    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            return server
        time.sleep(0.1)
    raise RuntimeError("server did not start")


def main() -> int:
    _hermetic.scrub(in_place=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18990)
    args = ap.parse_args()
    assert 18990 <= args.port <= 18999

    import anthropic
    import httpx
    import openai
    from tests.unit.faults.harness import FakeEngine, Script

    from yunshu_gateway.main import create_app
    from yunshu_gateway.routers import anthropic as anth_router
    from yunshu_gateway.routers import chat as chat_router
    from yunshu_gateway.routers import responses as resp_router

    results: list[dict] = []
    app = create_app()
    reg = app.state.registry
    engine = FakeEngine(Script.ok("a", "b"))
    server = None
    try:
        server = serve(app, args.port)
        reg.set_engine(engine)  # after the lifespan startup
        base = f"http://127.0.0.1:{args.port}"
        oa = openai.OpenAI(base_url=base + "/v1", api_key="x", max_retries=0)
        an = anthropic.Anthropic(base_url=base, api_key="x", max_retries=0)
        msgs = [{"role": "user", "content": "hi"}]

        def oa_chat(**kw):
            for _ in oa.chat.completions.create(
                model="m", messages=msgs, stream=True, **kw
            ):
                pass

        def oa_resp():
            # the SDK does not raise on a failed Responses stream: it yields response.failed / error
            for ev in oa.responses.create(model="m", input="hi", stream=True):
                if ev.type == "response.failed":
                    msg = ev.response.error.message if ev.response.error else ""
                    raise openai.APIError(msg, httpx.Request("POST", base), body=None)
                if ev.type == "error":
                    raise openai.APIError(
                        ev.message, httpx.Request("POST", base), body=None
                    )

        def an_msg():
            with an.messages.stream(model="m", max_tokens=8, messages=msgs) as s:
                for _ in s:
                    pass

        # 1. engine fails after two tokens
        engine.script = Script.error_after(2, RuntimeError(SECRET))
        for name, fn, cls in (
            ("openai chat mid-stream", oa_chat, classify_openai_failure),
            ("openai responses mid-stream", oa_resp, classify_openai_failure),
            ("anthropic messages mid-stream", an_msg, classify_anthropic_failure),
        ):
            try:
                fn()
                results.append(verdict(name, False, "stream finished without an error"))
            except Exception as exc:  # noqa: BLE001
                ok, text = cls(exc)
                results.append(verdict(name, ok, text))

        # 2. the open of the stream itself fails (header already out)
        def boom(*a, **k):
            raise RuntimeError(SECRET)

        patched = (
            (chat_router, "_open_chat_stream"),
            (resp_router, "_open_response_stream"),
            (anth_router, "_open_stream"),
        )
        originals = [getattr(m, a) for m, a in patched]
        for mod, attr in patched:
            setattr(mod, attr, boom)
        for name, fn, cls in (
            ("openai chat open-failure", oa_chat, classify_openai_failure),
            ("anthropic messages open-failure", an_msg, classify_anthropic_failure),
        ):
            try:
                fn()
                results.append(verdict(name, False, "stream finished without an error"))
            except Exception as exc:  # noqa: BLE001
                ok, text = cls(exc)
                results.append(verdict(name, ok, text))

        for (mod, attr), original in zip(patched, originals, strict=True):
            setattr(mod, attr, original)

        # 3. n=2 chat stream, one choice out of memory
        engine.script = Script.error_after(1, MemoryError())
        try:
            oa_chat(n=2)
            results.append(verdict("openai chat n=2 oom", False, "no error"))
        except Exception as exc:  # noqa: BLE001
            ok, text = classify_openai_failure(exc)
            results.append(
                verdict("openai chat n=2 oom", ok and "memory" in text.lower(), text)
            )
    finally:
        if server is not None:
            server.should_exit = True
    for r in results:
        print(json.dumps(r), flush=True)
    return 0 if results and all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
