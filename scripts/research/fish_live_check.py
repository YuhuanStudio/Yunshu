"""The Fish voice stack as a user meets it, on one throwaway server: Drama-3 speech, a clone of its own output and
a saved voice (each transcribed back by the ASR model), a spoken question to a chat model that hears, and ten
Realtime turns under semantic_vad (ATD) and ten under server_vad, sent at speaking pace.

For each turn the time from the last spoken sample to the first audio of the reply, split into: the turn detector's
decision (speech_stopped), the commit with its transcription (response.created), the model's first words, the rest
of its reply, and the voice's first audio. A turn whose reply ATD had drafted ahead shows the later parts as
nothing: they were made before the turn ended.

The server is always killed. A failed step makes the exit nonzero after the others have run.
"""

import argparse
import base64
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TURNS = (
    "What is seven plus five?",
    "Which day comes right after Monday?",
    "法国的首都是哪个城市？",
    "How many legs does a spider have?",
    "熟透的香蕉是什么颜色？",
    "Please tell me one thing I should pack for a rainy trip.",
    "星期一的下一天是星期几？",
    "What color is the sky on a clear day?",
    "蜘蛛有几条腿？",
    "Thank you. Can you say goodbye in one sentence?",
)  # fmt: skip
PARTS = ("turn_detected", "committed", "first_words", "rest_of_reply", "voice")
AUDIO = "response.output_audio.delta"
WORDS = "response.output_audio_transcript.delta"


def trim_silence(pcm: np.ndarray, floor: float = 0.01) -> np.ndarray:
    """``pcm`` (float) without the quiet ends, so its last sample is the end of speech."""
    loud = np.flatnonzero(np.abs(pcm) > floor)
    return pcm[loud[0] : loud[-1] + 1] if loud.size else pcm[:0]


def breakdown(spoken_end: float, events: list[tuple[float, str]]) -> dict:
    """Milliseconds of each part between the end of speech and the first reply audio, from client event times."""

    def first(kind: str) -> float | None:
        return next((t for t, k in events if k == kind and t >= spoken_end), None)

    stopped = first("input_audio_buffer.speech_stopped")
    created = first("response.created")
    words = first(WORDS)
    audio = first(AUDIO)
    if stopped is None or audio is None:
        raise RuntimeError("no end of turn or no reply audio")
    marks = [spoken_end, stopped]
    for t in (created, words):
        marks.append(min(max(t if t is not None else marks[-1], marks[-1]), audio))
    # the reply's last words before the first audio: synthesis waits for them
    before = [t for t, k in events if k == WORDS and marks[-1] <= t <= audio]
    marks += [max(before, default=marks[-1]), audio]
    out = {
        name: round((b - a) * 1000)
        for name, a, b in zip(PARTS, marks[:-1], marks[1:], strict=True)
    }
    out["total"] = round((audio - spoken_end) * 1000)
    return out


def answered(
    spoken_end: float | None, events: list[tuple[float, str]], status: str
) -> bool:
    """A completed reply to the whole clip: the turn's end was detected after its last sample was sent."""
    return (
        status == "completed"
        and spoken_end is not None
        and any(
            k == "input_audio_buffer.speech_stopped" and t >= spoken_end
            for t, k in events
        )
        and any(k == AUDIO and t >= spoken_end for t, k in events)
    )


def flow(audio: list[tuple[float, float]], words: list[float]) -> dict:
    """The longest silence a player would have inside the reply (``audio``: arrival time and seconds of each delta),
    and text deltas per second before the voice started and while it ran."""
    gap, end = 0.0, None
    for at, seconds in audio:
        if end is not None:
            gap = max(gap, at - end)
        end = max(at, end or at) + seconds
    start = audio[0][0] if audio else float("inf")

    def rate(times):
        span = times[-1] - times[0] if len(times) > 1 else 0
        return round((len(times) - 1) / span, 1) if span > 0 else None

    return {
        "longest_gap": round(gap * 1000),
        "text_per_s_alone": rate([t for t in words if t < start]),
        "text_per_s_voice": rate([t for t in words if t >= start]),
    }


def medians(rows: list[dict]) -> dict:
    keys = (*PARTS, "total", "longest_gap", "text_per_s_alone", "text_per_s_voice")
    have = {k: [r[k] for r in rows if r.get(k) is not None] for k in keys}
    return {k: statistics.median(v) for k, v in have.items() if v}


def reference_cost(client, url, model, short, long) -> dict:
    """Milliseconds to the first and the last byte of a streamed sentence cloned from a short and from a long
    reference (``(wav, text)`` each): what a session's longer reference costs before every sentence."""
    out = {}
    for name, (wav, text) in (("short", short), ("long", long)):
        rows = []
        for i in range(4):
            body = {
                "model": model,
                "input": "The museum opens at nine tomorrow morning.",
                "ref_audio": base64.b64encode(wav).decode(),
                "ref_text": text,
                "seed": 3,
            }
            start, first = time.perf_counter(), None
            with client.stream(
                "POST", f"{url}/v1/audio/speech/stream", json=body
            ) as reply:
                reply.raise_for_status()
                for _ in reply.iter_bytes():
                    first = first or time.perf_counter()
            if i:  # the first call warms up
                rows.append((first - start, time.perf_counter() - start))
        out[name] = {
            "reference_s": round(
                (len(wav) - 44) / 2 / int.from_bytes(wav[24:28], "little"), 1
            ),
            "first_ms": round(1000 * statistics.median(r[0] for r in rows)),
            "total_ms": round(1000 * statistics.median(r[1] for r in rows)),
        }
    return out


def realtime_turns(url, token, model, session, clips, rows=None) -> list[dict]:
    """One socket, one turn per clip: sent at speaking pace, then silence until the reply is over."""
    from websockets.sync.client import connect

    rows = (
        [] if rows is None else rows
    )  # a caller's list keeps the turns before a failure
    chunk = 4800  # 100 ms of 24 kHz PCM16
    with connect(
        f"{url.replace('http', 'ws')}/v1/realtime?model={model}",
        additional_headers={"Authorization": f"Bearer {token}"},
        max_size=None,
    ) as ws:
        ws.recv(timeout=60)
        ws.send(json.dumps({"type": "session.update", "session": session}))
        for i, pcm in enumerate(clips):
            events: list[tuple[float, str]] = []
            sound: list[tuple[float, float]] = []
            said, spoken_end, done, clock = "", None, False, time.perf_counter()
            at, ended = 0, []
            play_until = 0.0  # when a player would be through the reply's audio
            # a real user answers after hearing the reply: the next clip waits for it
            while not done or time.perf_counter() < play_until:
                piece = pcm[at : at + chunk] if at < len(pcm) else bytes(chunk)
                audio = base64.b64encode(piece).decode()
                ws.send(
                    json.dumps({"type": "input_audio_buffer.append", "audio": audio})
                )
                at += chunk
                if spoken_end is None and at >= len(pcm):
                    spoken_end = time.perf_counter() + 0.1 * len(piece) / chunk
                clock += 0.1
                while (left := clock - time.perf_counter()) > 0:
                    try:
                        ev = json.loads(ws.recv(timeout=left))
                    except TimeoutError:
                        break
                    events.append((time.perf_counter(), ev["type"]))
                    if ev["type"] == "error":
                        raise RuntimeError(f"turn {i + 1}: {ev['error']}")
                    if ev["type"] == AUDIO:  # PCM16 at 24 kHz, base64
                        sound.append((events[-1][0], len(ev["delta"]) * 3 / 4 / 48000))
                        play_until = max(play_until, events[-1][0]) + sound[-1][1]
                    if ev["type"] == WORDS:
                        said += ev["delta"]
                    if ev["type"] == "response.done":
                        ended.append(ev["response"]["status"])
                        # a pause inside the question can end a turn early: that reply is not the measured one
                        done = done or answered(spoken_end, events, ended[-1])
                if not done and at > len(pcm) + 90 * 48000:
                    seen = [k for _, k in events if not k.endswith(".delta")]
                    raise RuntimeError(
                        f"turn {i + 1}: no reply in 90 s of silence, after {seen[-12:]}"
                    )
            row = breakdown(spoken_end, events)
            row.update(flow(sound, [t for t, k in events if k == WORDS]))
            row["responses"] = ended
            row.update(turn=i + 1, question=TURNS[i], reply=said[:120])
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drama", type=Path, required=True)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--chat", type=Path, required=True)
    parser.add_argument("--atd", type=Path, required=True)
    parser.add_argument(
        "--hears", action="store_true", help="the chat model takes audio"
    )
    parser.add_argument("--out", type=Path, required=True, help="directory")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    args = parser.parse_args()

    import httpx
    from covaudit_session import Srv
    from drama3_run import cer, speak, transcribe, wav_bytes
    from realtime_audio_modes import as_bytes, pcm24

    args.out.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="live-", dir=args.scratch))
    mdir = home / "models"
    mdir.mkdir()
    for m in (args.drama, args.asr, args.chat):
        (mdir / m.name).symlink_to(m.resolve())
    token = "live-check-token"
    srv = Srv(
        str(args.chat),
        args.src,
        home,
        home / "server.log",
        [
            f"YUNSHU_AUTH_TOKEN={token}",
            f"YUNSHU_REALTIME_TURN_MODEL={args.atd}",
            # the throwaway server saves a voice: a full scratch volume must not refuse it (507)
            "YUNSHU_CACHE_RESERVE_PCT=1",
        ]
        + (["YUNSHU_REALTIME_AUDIO_INPUT=direct"] if args.hears else []),
        models_dir=str(mdir),
        token=token,
    )
    result: dict = {"checks": {}, "turns": {}, "failed": []}

    def check(name, ok, detail):
        result["checks"][name] = detail
        print(f"{'ok' if ok else 'FAILED'} {name}: {detail}", flush=True)
        if not ok:
            result["failed"].append(name)

    try:
        srv.wait_ready()
        headers = {"Authorization": f"Bearer {token}"}
        with httpx.Client(headers=headers, timeout=900) as client:
            for m in (args.drama, args.asr, args.chat):
                r = client.post(f"{srv.url}/v1/models/load", json={"model": m.name})
                if r.status_code != 200:
                    raise RuntimeError(f"load {m.name}: {r.status_code} {r.text[:300]}")

            def said(name, row, text, lang):
                wav = wav_bytes(row.pop("pcm"), row.pop("rate", 24000))
                (args.out / f"{name}.wav").write_bytes(wav)
                heard = transcribe(client, srv.url, args.asr.name, wav, lang)
                check(name, cer(text, heard) <= 0.2, {**row, "heard": heard})
                return wav

            line = "The meeting moved to Thursday afternoon, so please bring the printed report."
            body = {"model": args.drama.name, "input": line, "seed": 7}
            own = said("speech", speak(client, srv.url, body), line, "en")
            other = (
                "I will water the plants tonight and lock the back door before I leave."
            )
            clone = {
                "model": args.drama.name,
                "input": other,
                "ref_audio": base64.b64encode(own).decode(),
                "ref_text": line,
            }
            said("clone", speak(client, srv.url, clone), other, "en")

            refs = []
            for text in (
                "Sure, here is the plan.",
                " ".join([line, other, line]),
            ):
                ref = {"model": args.drama.name, "input": text, "seed": 5}
                row = speak(client, srv.url, ref)
                refs.append((wav_bytes(row["pcm"], row.get("rate", 24000)), text))
            cost = reference_cost(client, srv.url, args.drama.name, *refs)
            check("reference_cost", True, cost)

            voice = None
            consent = client.post(
                f"{srv.url}/v1/audio/voice_consents",
                data={"name": "check", "language": "en"},
                files={"recording": ("c.wav", own, "audio/wav")},
            )
            if consent.status_code == 200:
                made = client.post(
                    f"{srv.url}/v1/audio/voices",
                    data={
                        "name": "check",
                        "consent": consent.json()["id"],
                        "ref_text": line,
                    },
                    files={"audio_sample": ("v.wav", own, "audio/wav")},
                )
                voice = made.json().get("id") if made.status_code == 200 else None
            check("enroll_voice", voice is not None, {"id_given": voice is not None})
            if voice:
                saved = {"model": args.drama.name, "input": other, "voice": voice}
                said("saved_voice", speak(client, srv.url, saved), other, "en")

            clips = []
            for i, text in enumerate(TURNS):
                r = client.post(
                    f"{srv.url}/v1/audio/speech",
                    json={
                        "model": args.drama.name,
                        "input": text,
                        "voice": voice or "alloy",
                        "seed": 11 + i,
                        "response_format": "wav",
                    },
                )
                r.raise_for_status()
                clips.append(as_bytes(trim_silence(pcm24(r.content))))

            if args.hears:
                wav = wav_bytes(clips[1], 24000)
                audio = {"data": base64.b64encode(wav).decode(), "format": "wav"}
                r = client.post(
                    f"{srv.url}/v1/chat/completions",
                    json={
                        "model": args.chat.name,
                        "temperature": 0,
                        "max_tokens": 512,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "input_audio", "input_audio": audio}
                                ],
                            }
                        ],
                    },
                )
                answer = (
                    r.json()["choices"][0]["message"]["content"]
                    if r.status_code == 200
                    else r.text[:300]
                )
                check(
                    "spoken_question",
                    r.status_code == 200 and "tuesday" in answer.lower(),
                    {"answer": answer},
                )

        for kind in ("semantic_vad", "server_vad"):
            session = {
                "type": "realtime",
                "output_modalities": ["audio"],
                "instructions": "Answer in one short sentence, in the language of the question.",
                "max_output_tokens": 1024,
                "audio": {"input": {"turn_detection": {"type": kind}}},
            }
            if voice:
                session["audio"]["output"] = {"voice": voice}
            try:
                rows = realtime_turns(srv.url, token, args.chat.name, session, clips)
                result["turns"][kind] = {"median_ms": medians(rows), "rows": rows}
                check(f"realtime_{kind}", len(rows) == len(TURNS), medians(rows))
            except Exception as e:  # noqa: BLE001 - the other detector is still measured
                check(f"realtime_{kind}", False, {"error": str(e)[:300]})
        # replies of several sentences: the silences between them and what the voice costs the text
        session["instructions"] = "Answer in six full sentences."
        session["audio"]["input"]["turn_detection"] = {"type": "server_vad"}
        try:
            long = [clips[5], clips[2], clips[7]]
            rows = realtime_turns(srv.url, token, args.chat.name, session, long)
            result["turns"]["long"] = {"median_ms": medians(rows), "rows": rows}
            check("realtime_long", len(rows) == 3, medians(rows))
        except Exception as e:  # noqa: BLE001
            check("realtime_long", False, {"error": str(e)[:300]})
        log = (home / "server.log").read_text(errors="replace")
        check("atd_loaded", "Realtime turn model loaded" in log, {})
    finally:
        srv.kill()
        (args.out / "server.log").write_bytes(
            (home / "server.log").read_bytes()[-300_000:]
        )
        (args.out / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1)
        )
    if result["failed"]:
        raise SystemExit(f"failed: {result['failed']}")


if __name__ == "__main__":
    main()
