"""Audio questions to the converted Fish Thinker on a throwaway server: the answers in Chinese and English, TTFT
for 8 s and 60 s clips, and decode tok/s with the MTP head and without it (one server each).

The clips are built from ``--clips``: ``en.wav`` / ``zh.wav`` holding the sentences of drama3_run.TEXTS (its
output) and ``--filler``, a longer recording that pads the 60 s case in front of the question's sentence. A
different amount of leading silence makes every request a new clip, so no TTFT is a cache hit.

The server is always killed. A failed request or a wrong answer makes the exit nonzero.
"""

import argparse
import base64
import io
import json
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# question about the clip, and the words one of which a right answer holds
QUESTIONS = {
    "en": ("Which day did the meeting move to?", ("thursday",)),
    "zh": ("会议改到了星期几？", ("星期四", "周四", "礼拜四")),
}
LONG_PROMPT = (
    "Listen to the clip, then write a detailed 200 word plan for that meeting."
)


def load_wav(path: Path, rate: int = 16000) -> np.ndarray:
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)
        source = w.getframerate()
    n = int(len(x) * rate / source)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x) / 32768


def build_clip(speech: np.ndarray, filler: np.ndarray, seconds: int, lead: int):
    """Exactly ``seconds`` of 16 kHz audio ending in ``speech``: ``lead`` * 40 ms of silence, then filler as
    needed. The speech is never cut; a clip too short for it is an error."""
    total, head = seconds * 16000, lead * 640
    room = total - head - len(speech)
    if room < 0:
        raise ValueError(f"the sentence does not fit in {seconds} s")
    pad = np.zeros(room, dtype=np.float32)
    if seconds > 30 and len(filler):
        repeats = room // len(filler)
        body = np.concatenate([filler] * repeats) if repeats else filler[:0]
        pad[: len(body)] = body
    return np.concatenate([np.zeros(head, np.float32), pad, speech.astype(np.float32)])


def wav_b64(x: np.ndarray) -> str:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return base64.b64encode(out.getvalue()).decode()


def right(answer: str, words) -> bool:
    return any(w in answer.lower() for w in words)


def user_turn(clip, question) -> dict:
    audio = {"data": wav_b64(clip), "format": "wav"}
    return {
        "role": "user",
        "content": [
            {"type": "input_audio", "input_audio": audio},
            {"type": "text", "text": question},
        ],
    }


def cached_tokens(usage: dict) -> int:
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0


def ask(client, url, model, clip, question, max_tokens, history=()) -> dict:
    body = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [*history, user_turn(clip, question)],
    }
    start = time.perf_counter()
    first, last, answer, thought, usage = None, None, "", "", None
    with client.stream("POST", f"{url}/v1/chat/completions", json=body) as r:
        if r.status_code != 200:
            raise RuntimeError(f"chat: {r.status_code} {r.read()[:400]!r}")
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if "error" in ev:
                raise RuntimeError(f"chat: {ev['error']}")
            usage = ev.get("usage") or usage
            for choice in ev.get("choices") or []:
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if delta.get("content") or reasoning:
                    last = time.perf_counter()
                    first = first or last
                    answer += delta.get("content") or ""
                    thought += reasoning or ""
    if first is None or not usage:
        raise RuntimeError("chat stream ended without text and usage")
    tokens = usage["completion_tokens"]
    return {
        "ttft_ms": round((first - start) * 1000),
        "tok_s": round((tokens - 1) / (last - first), 1) if last > first else None,
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": cached_tokens(usage),
        "completion_tokens": tokens,
        "answer": answer,
        "thought_chars": len(thought),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--filler", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--drafts", default="mtp,off")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    args = parser.parse_args()

    import httpx
    from covaudit_session import Srv

    speech = {
        lang: load_wav(args.clips / f"speech-{lang}-first.wav") for lang in QUESTIONS
    }
    filler = load_wav(args.filler)
    result, bad = {}, []
    try:
        for draft in args.drafts.split(","):
            home = Path(tempfile.mkdtemp(prefix="thinker-", dir=args.scratch))
            srv = Srv(
                str(args.model),
                args.src,
                home,
                home / "server.log",
                ["YUNSHU_APC_DISK=0", f"YUNSHU_DRAFT={draft}"],
            )
            rows = result[draft] = []
            try:
                srv.wait_ready()
                with httpx.Client(timeout=900) as client:
                    ask(client, srv.url, srv.model_id, speech["en"], "Hello.", 16)
                    lead = 0
                    for seconds in (8, 60):
                        for lang, (question, words) in QUESTIONS.items():
                            for _ in range(args.reps):
                                lead += 1
                                clip = build_clip(speech[lang], filler, seconds, lead)
                                row = ask(
                                    client, srv.url, srv.model_id, clip, question, 512
                                )
                                row.update(seconds=seconds, lang=lang, case="question")
                                row["right"] = right(row["answer"], words)
                                if not row["right"]:
                                    bad.append(f"{draft} {lang} {seconds}s")
                                rows.append(row)
                                print(json.dumps(row, ensure_ascii=False), flush=True)
                    # a second turn must restore the first one's audio from the prefix cache
                    lead += 1
                    early = build_clip(speech["en"], filler, 8, lead)
                    question = QUESTIONS["en"][0]
                    first = ask(client, srv.url, srv.model_id, early, question, 512)
                    past = [
                        user_turn(early, question),
                        {"role": "assistant", "content": first["answer"]},
                    ]
                    lead += 1
                    later = build_clip(speech["zh"], filler, 8, lead)
                    row = ask(
                        client,
                        srv.url,
                        srv.model_id,
                        later,
                        QUESTIONS["zh"][0],
                        512,
                        past,
                    )
                    row.update(case="second turn")
                    rows.append(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    # a checkpoint is never inside a clip: the third turn is the one that finds the history
                    past += [
                        user_turn(later, QUESTIONS["zh"][0]),
                        {"role": "assistant", "content": row["answer"]},
                    ]
                    lead += 1
                    last = build_clip(speech["en"], filler, 8, lead)
                    row = ask(client, srv.url, srv.model_id, last, question, 512, past)
                    row.update(case="third turn")
                    rows.append(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    if row["cached_tokens"] < 100:  # the first clip alone is 104
                        # B-508: the media restore rule keeps a short conversation at 0 after one miss
                        print(
                            f"NOTE {draft}: no prefix reuse on a short audio prompt (B-508)"
                        )
                    for _ in range(args.reps):
                        lead += 1
                        clip = build_clip(speech["en"], filler, 8, lead)
                        row = ask(client, srv.url, srv.model_id, clip, LONG_PROMPT, 512)
                        row.update(seconds=8, lang="en", case="long")
                        rows.append(row)
                        print(json.dumps(row, ensure_ascii=False), flush=True)
            finally:
                srv.kill()
                log = (home / "server.log").read_bytes()[-200_000:]
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.with_suffix(f".{draft}.log").write_bytes(log)
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    if bad:
        raise SystemExit(f"wrong answers: {bad}")


if __name__ == "__main__":
    main()
