"""SPEC-35 (adapted from SPEC-34 s34_turns.py, line/modal-coexist3 d02782c77) real-use turns: a voice turn (ASR -> Qwen4 -> TTS) and a document turn (OCR -> Qwen4) as Claude Agent SDK turns
through the Anthropic route of a private Yunshu or oMLX server (``--omlx``: OCR through a chat image, bearer key; the
victim rate is in characters per second, since oMLX has no /tokenize and the kept fraction is a ratio of two rates on the
same text; ``--aux-base``: the aux routes live on a second server, the separate arm), beside 1 and 2 Qwen4 victim decode streams.

Tools are in-process SDK MCP tools that call the server's own routes (the S28 turn did the same). For each turn and each
victim count: the turn wall time, each tool call's latency, and the victims' tok/s kept during the tool calls against the
windows before and after them, plus the worst decode gap inside a tool call. The server and the SDK venv are started by
the caller (s34_window.py); this script only drives them.

  python s34_turns.py --base http://127.0.0.1:18993 --work DIR --out out.jsonl --label base --concs 1,2 --reps 2
Run with the SDK venv's python (claude-agent-sdk, httpx); the analysis helpers import without it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LLM = "Qwen4-35B-A3B-oQ4e-mtp"
SPEECH = (
    "Please remind me that the quarterly review starts at nine tomorrow, and send the summary "
    "to the whole team before lunch."
)
ASR_MODEL = "Qwen3-ASR-1.7B-bf16"
TTS_MODEL = (
    "Kokoro-82M-bf16"  # --tts-model overrides (Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16)
)
OCR_MODEL = "GLM-OCR-bf16"
OMLX = False
AUX_BASE = ""


def tool_windows(steps: list[dict]) -> list[tuple[float, float]]:
    """The monotonic (start, end) of every tool call of a turn."""
    return [(s["t0"], s["t1"]) for s in steps if "t0" in s]


def summarize_turn(trace, calls, pre, post, margin: float = 0.4) -> dict:
    """The victim's tok/s inside the tool calls against the quiet windows before and after the whole turn (the agent's
    own generation between tool calls is neither: it shares the server by design)."""
    import s28_coexist as sc

    during = sc.merge_intervals(calls)
    alone = [(a + margin, b - margin) for a, b in (pre, post) if b - a > 2 * margin]
    r_alone, t_alone, d_alone = trace.rate(alone)
    r_during, t_during, d_during = trace.rate(during)
    gaps = trace.gaps(during)
    return {
        "llm_alone_tps": r_alone,
        "llm_during_tps": r_during,
        "llm_kept": (r_during / r_alone) if r_alone and r_during is not None else None,
        "during_s": round(d_during, 2),
        "alone_s": round(d_alone, 2),
        "max_gap_during_ms": round(max(gaps), 1) if gaps else None,
    }


def turn_record(label, turn, conc, wall, steps, summaries, ok, err) -> dict:
    """One output line: the turn and the victims' view of it (``summaries``: sc.summarize per victim)."""
    kept = [s["llm_kept"] for s in summaries if s.get("llm_kept") is not None]
    gaps = [
        s["max_gap_during_ms"]
        for s in summaries
        if s.get("max_gap_during_ms") is not None
    ]
    return {
        "label": label,
        "turn": turn,
        "conc": conc,
        "ok": ok,
        "error": err,
        "wall_s": round(wall, 3),
        "steps": [{k: v for k, v in s.items() if k not in ("t0", "t1")} for s in steps],
        "llm_kept": round(sum(kept) / len(kept), 3) if kept else None,
        "worst_gap_ms": max(gaps) if gaps else None,
        "per_victim": summaries,
    }


TOOLS: dict = {}  # the SdkMcpTool objects of the last build_tools call (the scripted turn calls their handlers)


def build_tools(base: str, work: Path, steps: list[dict]):
    import httpx
    from claude_agent_sdk import create_sdk_mcp_server, tool

    client = httpx.Client(
        base_url=base,
        timeout=900,
        headers={"Authorization": "Bearer local"} if OMLX else {},
    )

    def timed(name, fn):
        t0 = time.monotonic()
        out = fn()
        t1 = time.monotonic()
        steps.append({"step": name, "s": round(t1 - t0, 3), "t0": t0, "t1": t1})
        return out

    @tool(
        "transcribe_voice_note", "Transcribe the user's voice note (no arguments).", {}
    )
    async def asr(_a):
        def go():
            with (work / "voice.wav").open("rb") as fh:
                r = client.post(
                    "/v1/audio/transcriptions",
                    files={"file": ("v.wav", fh, "audio/wav")},
                    data={"model": ASR_MODEL},
                )
            r.raise_for_status()
            return r.json().get("text", "")

        text = await asyncio.to_thread(timed, "asr", go)
        return {"content": [{"type": "text", "text": text}]}

    @tool(
        "ocr_screenshot", "Read all text in the user's screenshot (no arguments).", {}
    )
    async def ocr(_a):
        def go():
            if OMLX:
                import base64

                b64 = base64.b64encode((work / "screenshot.png").read_bytes()).decode()
                r = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": OCR_MODEL,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": "data:image/png;base64," + b64
                                        },
                                    },
                                    {
                                        "type": "text",
                                        "text": "Read all the text in this image.",
                                    },
                                ],
                            }
                        ],
                        "max_tokens": 1024,
                        "temperature": 0,
                    },
                )
                r.raise_for_status()
                return (r.json()["choices"][0]["message"]["content"] or "")[:1500]
            with (work / "screenshot.png").open("rb") as fh:
                r = client.post(
                    "/v1/ocr",
                    files={"file": ("s.png", fh, "image/png")},
                    data={"model": OCR_MODEL},
                )
            r.raise_for_status()
            return (r.json().get("text") or "")[:1500]

        text = await asyncio.to_thread(timed, "ocr", go)
        return {"content": [{"type": "text", "text": text}]}

    @tool("speak", "Say a short sentence aloud to the user.", {"sentence": str})
    async def speak(a):
        def go():
            r = client.post(
                "/v1/audio/speech",
                json={
                    "model": TTS_MODEL,
                    "input": a["sentence"][:200],
                    "voice": "af_heart" if "Kokoro" in TTS_MODEL else "alloy",
                    "response_format": "wav",
                },
            )
            r.raise_for_status()
            return len(r.content)

        n = await asyncio.to_thread(timed, "tts", go)
        return {"content": [{"type": "text", "text": f"spoken, {n} bytes of audio"}]}

    TOOLS.update(asr=asr, ocr=ocr, speak=speak)
    return create_sdk_mcp_server("aux", tools=[asr, ocr, speak]), client


PROMPTS = {
    "voice": (
        "Step 1: call transcribe_voice_note. Step 2: write one short sentence confirming what the user asked. "
        "Step 3: call speak with that sentence."
    ),
    "doc": (
        "Step 1: call ocr_screenshot. Step 2: write one sentence saying what the screenshot is about."
    ),
}
TURN_TIMEOUT_S = 240  # an agent turn that has not finished by then is a failed turn (the oMLX preflight hung 30 min without it)
NEEDED = {"voice": {"asr", "tts"}, "doc": {"ocr"}}


async def run_turn(
    base: str, work: Path, turn: str
) -> tuple[float, list[dict], bool, str | None]:
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

    steps: list[dict] = []
    server, client = build_tools(AUX_BASE or base, work, steps)
    allowed = {
        "voice": ["mcp__aux__transcribe_voice_note", "mcp__aux__speak"],
        "doc": ["mcp__aux__ocr_screenshot"],
    }[turn]
    opts = ClaudeAgentOptions(
        model=LLM,
        mcp_servers={"aux": server},
        allowed_tools=allowed,
        tools=[],
        setting_sources=[],
        max_turns=8,
        system_prompt="You are a desktop assistant. Use the tools exactly as asked, then answer briefly.",
        env={
            **os.environ,
            "ANTHROPIC_BASE_URL": base,
            "ANTHROPIC_API_KEY": "local",
            "ANTHROPIC_AUTH_TOKEN": "local",
        },
    )
    t0 = time.monotonic()
    err, done = None, False
    try:

        async def drive() -> None:
            nonlocal done
            async for m in query(prompt=PROMPTS[turn], options=opts):
                if isinstance(m, ResultMessage):
                    done = not m.is_error

        await asyncio.wait_for(drive(), TURN_TIMEOUT_S)
    except Exception as e:  # recorded; the turn fails closed
        err = repr(e)
    wall = time.monotonic() - t0
    client.close()
    ok = err is None and done and NEEDED[turn] <= {s["step"] for s in steps}
    return (
        wall,
        steps,
        ok,
        err if err or ok else "turn incomplete: " + str([s["step"] for s in steps]),
    )


async def run_turn_scripted(
    base: str, work: Path, turn: str
) -> tuple[float, list[dict], bool, str | None]:
    """The same steps in a fixed order with the aux tools called directly: for an arm whose model never emits tool_use, the
    coexistence measurement (aux steps beside the main LLM's decode, one short LLM reply between them) still runs."""
    import httpx

    steps: list[dict] = []
    _, client = build_tools(AUX_BASE or base, work, steps)
    llm = httpx.Client(
        base_url=base,
        timeout=900,
        headers={"Authorization": "Bearer local"} if OMLX else {},
    )

    def reply(prompt: str) -> str:
        t0 = time.monotonic()
        r = llm.post(
            "/v1/chat/completions",
            json={
                "model": LLM,
                "max_tokens": 60,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        r.raise_for_status()
        steps.append(
            {
                "step": "llm",
                "s": round(time.monotonic() - t0, 3),
                "t0": t0,
                "t1": time.monotonic(),
            }
        )
        return r.json()["choices"][0]["message"]["content"] or ""

    t0 = time.monotonic()
    err = None
    try:
        if turn == "voice":
            text = (await TOOLS["asr"].handler({}))["content"][0]["text"]
            sentence = await asyncio.to_thread(
                reply, f"Confirm in one short sentence what the user asked: {text}"
            )
            await TOOLS["speak"].handler(
                {"sentence": sentence.strip()[:200] or "Done."}
            )
        else:
            text = (await TOOLS["ocr"].handler({}))["content"][0]["text"]
            await asyncio.to_thread(
                reply,
                f"In one sentence, what is this screenshot about? Text: {text[:600]}",
            )
    except Exception as e:
        err = repr(e)
    wall = time.monotonic() - t0
    client.close()
    llm.close()
    ok = err is None and NEEDED[turn] <= {s["step"] for s in steps}
    return wall, steps, ok, err


def main() -> int:
    global TTS_MODEL, OMLX, AUX_BASE
    import s28_coexist as sc

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--concs", default="1,2")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--turns", default="voice,doc")
    ap.add_argument("--tts-model", default=TTS_MODEL)
    ap.add_argument("--omlx", action="store_true")
    ap.add_argument(
        "--scripted",
        action="store_true",
        help="fixed step order, no agent loop (the model need not call tools)",
    )
    ap.add_argument("--aux-base", default="")
    a = ap.parse_args()
    TTS_MODEL, OMLX, AUX_BASE = a.tts_model, a.omlx, a.aux_base
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    prod = sc.Prod(base=a.base, key_file=None)
    aux = sc.Prod(base=a.aux_base or a.base, key_file=None)
    if a.omlx:
        prod.http.headers["Authorization"] = "Bearer local"
        aux.http.headers["Authorization"] = "Bearer local"
    sc.make_screenshot(work / "screenshot.png")
    # the voice note: the S28 sentence spoken by Kokoro (fixture, made once)
    if not (work / "voice.wav").exists():
        r = aux.http.post(
            "/v1/audio/speech",
            json={
                "model": "Kokoro-82M-bf16",
                "input": SPEECH,
                "voice": "af_heart",
                "response_format": "wav",
            },
        )
        r.raise_for_status()
        (work / "voice.wav").write_bytes(r.content)
    count = len  # characters, see the module docstring
    fails = 0
    for conc in [int(x) for x in a.concs.split(",")]:
        for turn in a.turns.split(","):
            for rep in range(
                a.reps + 1
            ):  # rep 0 is the warm-up (model loads), not recorded
                vs = [sc.Victim(prod) for _ in range(conc)]
                for v in vs:
                    v.start()
                try:
                    t0 = time.monotonic()
                    while time.monotonic() - t0 < 120 and not all(v.times for v in vs):
                        time.sleep(0.05)
                    time.sleep(6.0)
                    pre0 = time.monotonic()
                    time.sleep(6.0)
                    pre1 = time.monotonic()
                    wall, steps, ok, err = asyncio.run(
                        (run_turn_scripted if a.scripted else run_turn)(
                            a.base, work, turn
                        )
                    )
                    post0 = time.monotonic()
                    time.sleep(6.0)
                    post1 = time.monotonic()
                finally:
                    for v in vs:
                        v.stop()
                if rep == 0:
                    continue
                calls = tool_windows(steps)
                sums = (
                    [
                        summarize_turn(
                            v.trace(count), calls, (pre0, pre1), (post0, post1)
                        )
                        for v in vs
                    ]
                    if calls
                    else []
                )
                rec = turn_record(a.label, turn, conc, wall, steps, sums, ok, err)
                rec["rep"] = rep
                rec["mode"] = "scripted" if a.scripted else "sdk"
                with open(a.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
                fails += 0 if ok else 1
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
