"""Real-server smoke for the realtime / tool audit fixes.

    scripts/realmodel/serve_and_run.sh MODEL PORT scripts/verify/svc_audit_realcheck.py PORT

Checks over a real WebSocket against the real engine: malformed / binary frames keep the session, invalid
session fields are refused (methods cannot be overwritten, VAD fields are numbers), GA turn_detection flags
round-trip, a text response.create still answers, a quota-limited key is counted for a WebRTC-style binding is covered by
unit tests. Exit 1 on any failure.
"""

from __future__ import annotations

import asyncio
import json
import sys

import websockets

PORT = sys.argv[1]
URL = f"ws://localhost:{PORT}/v1/realtime"
FAILED = 0


def chk(name, ok, detail=""):
    global FAILED
    FAILED += 0 if ok else 1
    print(
        ("PASS " if ok else "FAIL ")
        + name
        + " :: "
        + str(detail)[:200].replace("\n", " "),
        flush=True,
    )


async def recv_until(ws, want, limit=40, timeout=60):
    seen = []
    for _ in range(limit):
        ev = json.loads(await asyncio.wait_for(ws.recv(), timeout))
        seen.append(ev)
        if ev["type"] in want:
            return ev, seen
    return None, seen


async def main():
    async with websockets.connect(URL) as ws:
        first, _ = await recv_until(ws, {"session.created"})
        chk("session.created", first is not None)
        for frame in ("[]", "null", "123", b"\x00\x01\x02"):
            await ws.send(frame)
            err, _ = await recv_until(ws, {"error"})
            chk(
                f"malformed frame {frame!r} -> error event",
                err is not None and err["error"]["type"] == "invalid_request_error",
                err,
            )
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"update": "x", "to_dict": 1, "tools": "x"},
                }
            )
        )
        errs = []
        upd = None
        for _ in range(6):
            ev = json.loads(await asyncio.wait_for(ws.recv(), 30))
            if ev["type"] == "error":
                errs.append(ev)
            if ev["type"] == "session.updated":
                upd = ev
                break
        chk(
            "session.update with method names / wrong types: refused, session still answers",
            upd is not None and errs,
            (len(errs), upd and upd["session"]["tools"]),
        )
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "turn_detection": {"type": "server_vad", "threshold": "high"}
                    },
                }
            )
        )
        ev, seen = await recv_until(ws, {"session.updated"})
        chk(
            "non-numeric threshold refused",
            any(e["type"] == "error" for e in seen),
            [e["type"] for e in seen],
        )
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "modalities": ["text"],
                        "instructions": "Answer with one word.",
                    },
                }
            )
        )
        await recv_until(ws, {"session.updated"})
        await ws.send(
            json.dumps(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Say the word hello."}
                        ],
                    },
                }
            )
        )
        await recv_until(ws, {"conversation.item.created", "conversation.item.added"})
        await ws.send(json.dumps({"type": "response.create"}))
        done, seen = await recv_until(ws, {"response.done"}, limit=400)
        chk(
            "text response after all of that",
            done is not None and done["response"]["status"] == "completed",
            done and done["response"]["status"],
        )
    # R10: speech_started / speech_stopped milliseconds sit on the session's audio timeline (idle silence is trimmed)
    import base64
    import struct

    async with websockets.connect(URL) as ws:
        await recv_until(ws, {"session.created"})
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.5,
                            "prefix_padding_ms": 100,
                            "silence_duration_ms": 200,
                            "create_response": False,
                        }
                    },
                }
            )
        )
        await recv_until(ws, {"session.updated"})

        async def push(pcm: bytes) -> None:
            await ws.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(pcm).decode(),
                    }
                )
            )

        quiet = bytes(2400 * 2)  # 100 ms at 24 kHz
        loud = struct.pack("<2400h", *([16000] * 2400))
        for _ in range(30):
            await push(quiet)
        await push(loud)
        for _ in range(4):
            await push(quiet)
        started, seen = await recv_until(
            ws, {"input_audio_buffer.speech_started"}, limit=50
        )
        chk(
            "R10 speech_started on the stream timeline",
            started is not None and started["audio_start_ms"] == 3000,
            started,
        )
        stopped, seen = await recv_until(
            ws, {"input_audio_buffer.speech_stopped"}, limit=50
        )
        chk(
            "R10 speech_stopped on the stream timeline",
            stopped is not None and stopped["audio_end_ms"] == 3100,
            stopped,
        )
    async with websockets.connect(URL) as ws:
        await recv_until(ws, {"session.created"})
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "audio": {
                            "input": {
                                "turn_detection": {
                                    "type": "server_vad",
                                    "create_response": False,
                                    "interrupt_response": False,
                                }
                            }
                        }
                    },
                }
            )
        )
        ev, _ = await recv_until(ws, {"session.updated"})
        td = ev["session"]["audio"]["input"]["turn_detection"]
        chk(
            "GA create_response / interrupt_response echoed as set",
            td.get("create_response") is False
            and td.get("interrupt_response") is False,
            td,
        )
    return FAILED


sys.exit(1 if asyncio.run(main()) else 0)
