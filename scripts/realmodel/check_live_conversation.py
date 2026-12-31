"""Real conversations with the live full-duplex talk, judged on what a person would hear.

    check_live_conversation.py --model CHECKPOINT --out RUN [--scenarios pause,interrupt] [--variants tw-sum]
    check_live_conversation.py --model CHECKPOINT --out RUN --long audio|camera --minutes 30
    check_live_conversation.py --model CHECKPOINT --out RUN --together
    check_live_conversation.py --judge RUN        judge the recorded talks again, no model

The person is macOS ``say`` in several voices (no model), mixed with noise, music or other speakers made here, sent as
a microphone would: 100 ms at a time, in real time. The talks are data: live_conversation_scenarios.py. Every talk
writes RUN/<scenario>.<variant>.{jsonl,json,txt,wav}: the wire events, what happened and the verdict, a text timeline,
and both sides as sound (left the person, right the model). A talk with a verdict is not held again, so a stopped run
goes on where it was. Run through gpuq. Never connects to an external server.

What counts as passed, fixed before the first run. The words follow Full-Duplex-Bench: v1 (arXiv 2503.04721) for the
takeover rate and what a backchannel is, v1.5 (2507.23159) for respond or resume, stop latency = model stop - person's
start and response latency = model start - person's end, and the sound levels of other speakers; v3 (2604.04847) for
tools (all the expected calls with the right arguments and no other one) and for starting before the person has
finished. Where a benchmark records a number without a limit, the limit here is ours and the number is reported too.

 silent      nothing but backchannels (under 1 s and under two words) between the two moments: takeover rate 0.
 responds    sound starts within 4 s after the person finished (v1.5 calls about 1.5 s human: the latency is kept).
 says        the transcript holds one of the words, within the seconds named after the person finished.
 continues   it was speaking when the other sound began and the same turn is still heard 2 s after that sound
             ended (resume).
             Not speaking at the start: untested, never passed.
 stops       it was speaking when the person cut in and the sound ends (a gap of 0.5 s) within 1.0 s of their first
             sound. One second is what a person expects; one step of the model is one second, so the latency itself
             is what to read. Not speaking: untested.
 calls       the tool calls are exactly these, in order, each argument holding one of the words.
 reminds     one turn for each time the thing happens, each starting 0 to 5 s after it and naming it, and no other
             turn (Omni-StreamingEval, arXiv 2605.17360: 0 <= response - event <= 5 s, one to one). With a label:
             its turns are answers to the person, not reminders.
 seen        the words are in what starts to be said 0 to 5 s after the moment (same source).
 silent_of   the words are not said between the two moments (it may not know before it is shown).
 case_actions  the maker's case (OmniLiveAct): each expected call once, its argument as the maker's matcher takes it,
             arriving within 2 s before or after its trigger (case.json), no call while the instruction is spoken, no
             other call. Arrival is when the client has it, one unit of 1 s after the frame.
 handles     after each call, within 8 s, it says the result (maker: result_handling).
 reads       every item is in the transcript, in one of its spellings.
 language    what it says is in the language and script named.
 then_quiet  after the answer ends (5 s without sound) it does not speak again.
 no_errors   the server refused nothing and the talk did not end.

A talk in which this script's own microphone fell more than 0.3 s behind its clock is untested.

Every talk must also have heard the model (or seen a tool call): a talk in which nothing happens never passes.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import io
import json
import re
import socket
import subprocess
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from scripts.realmodel import live_conversation_scenarios as data  # noqa: E402

RESPOND_S = 4.0
STOP_S = 1.0
GAP_S = 0.5  # a silence this long ends what is heard
NOTICE_S = 5.0
RESUME_S = 2.0
MIC_LATE_S = 0.3  # a talk held with a microphone later than this is not judged
OUT_RATE = 24000
FRAME_S = 0.1
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"

# ---------------------------------------------------------------- sound


def say(text: str, voice: str, rate: int, work: Path) -> np.ndarray:
    """``text`` spoken by macOS, mono floats at ``rate``, without the silence at both ends."""
    work.mkdir(parents=True, exist_ok=True)
    aiff, wav = work / "say.aiff", work / "say.wav"
    subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", f"LEI16@{rate}", "-c", "1", aiff, wav],
        check=True,
    )
    with wave.open(str(wav), "rb") as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32)
    pcm = pcm / 32768
    loud = np.flatnonzero(np.abs(pcm) > 0.01)
    if not loud.size:
        raise RuntimeError(f"say produced no sound for voice {voice}")
    return pcm[loud[0] : loud[-1] + 1]


def rms(x: np.ndarray) -> float:
    active = x[np.abs(x) > 0.005]
    return float(np.sqrt(np.mean(np.square(active)))) if active.size else 0.0


def at_level(x: np.ndarray, level_db: float, speech_rms: float) -> np.ndarray:
    """``x`` scaled so that it lies ``level_db`` against speech of ``speech_rms``."""
    own = float(np.sqrt(np.mean(np.square(x)))) or 1.0
    return (x * (speech_rms * 10 ** (level_db / 20) / own)).astype(np.float32)


def music(seconds: float, rate: int) -> np.ndarray:
    """A plain chord progression with a beat: four chords, two beats a second."""
    t = np.arange(int(seconds * rate)) / rate
    roots = np.array([261.6, 220.0, 174.6, 196.0])[(t // 2).astype(int) % 4]
    out = sum(
        np.sin(2 * np.pi * roots * k * t) / n
        for n, k in enumerate((1, 1.26, 1.5, 2), 1)
    )
    return (out * (0.3 + 0.7 * np.exp(-6 * (t % 0.5)))).astype(np.float32)


def far(x: np.ndarray, rate: int, cut_hz: float, cut_db: float, echoes) -> np.ndarray:
    """``x`` as heard from somewhere else in the room: less above ``cut_hz``, with reflections."""
    spectrum = np.fft.rfft(x)
    freq = np.fft.rfftfreq(x.size, 1 / rate)
    spectrum[freq > cut_hz] *= 10 ** (cut_db / 20)
    out = np.fft.irfft(spectrum, x.size).astype(np.float32)
    heard = out.copy()
    for delay, gain_db in echoes:
        n = int(delay * rate)
        heard[n:] += out[:-n] * 10 ** (gain_db / 20)
    return heard


def sound_of(item: dict, rate: int, speech_rms: float, work: Path, rng) -> np.ndarray:
    if "wav" in item:
        return recorded(item["wav"], rate)
    kind = item.get("noise")
    if kind is None:
        return say(item["say"], item["voice"], rate, work)
    if kind == "white":
        x = rng.normal(0, 1, int(item["seconds"] * rate)).astype(np.float32)
    elif kind == "music":
        x = music(item["seconds"], rate)
    else:
        x = say(item["say"], item["voice"], rate, work)
        if "seconds" in item:
            x = np.resize(x, int(item["seconds"] * rate))
        # Full-Duplex-Bench v1.5: background speech, and speech to somebody else
        x = (
            far(x, rate, 3000, -40, [(0.1, -10)])
            if kind == "tv"
            else far(x, rate, 4000, -5, [(0.045, -6), (0.12, -12)])
        )
    return at_level(x, item["level_db"], speech_rms)


def frame_url(path: str) -> str:
    """A recorded frame as a data URL; our API takes pictures of at most 1024 pixels, so a larger one is shrunk."""
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((1024, 1024))
        raw = io.BytesIO()
        image.save(raw, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(raw.getvalue()).decode()


def recorded(path: str, rate: int) -> np.ndarray:
    with wave.open(path, "rb") as f:
        if (f.getnchannels(), f.getsampwidth()) != (1, 2):
            raise ValueError("a recording must be mono PCM16")
        pcm = (
            np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32)
            / 32768
        )
        own = f.getframerate()
    if own == rate:
        return pcm
    at = np.arange(int(pcm.size * rate / own)) * (own / rate)
    return np.interp(at, np.arange(pcm.size), pcm).astype(np.float32)


def picture(spec: dict) -> str:
    from PIL import Image, ImageDraw, ImageFont

    color, shape = spec.get("color", "white"), spec.get("shape")
    image = Image.new(
        "RGB",
        (640, 480),
        "white" if shape or "text" in spec or "dots" in spec else color,
    )
    draw = ImageDraw.Draw(image)
    if shape == "circle":
        draw.ellipse((170, 90, 470, 390), fill=color)
    elif shape == "square":
        draw.rectangle((170, 90, 470, 390), fill=color)
    for n in range(spec.get("dots", 0)):
        x, y = 80 + 180 * (n % 3), 80 + 200 * (n // 3)
        draw.ellipse((x, y, x + 110, y + 110), fill="black")
    if text := spec.get("text"):
        font = ImageFont.truetype(FONT, 48)
        draw.multiline_text((40, 140), text, fill="black", font=font, spacing=24)
    raw = io.BytesIO()
    image.save(raw, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(raw.getvalue()).decode()


# ---------------------------------------------------------------- what was heard


def words_of(text: str) -> int:
    """Words of a transcript: each Chinese character is one, else what spaces part."""
    han = len(re.findall(r"[㐀-鿿]", text))
    return han + len(re.findall(r"[A-Za-z0-9']+", text))


def segments(chunks: list[dict]) -> list[dict]:
    """Stretches of audible speech from the played chunks ``{start, end, text, response, spans}``.

    ``spans`` are the audible stretches inside a chunk. A silence of GAP_S or another response parts two segments.
    """
    out: list[dict] = []
    silent_words: dict = {}
    for chunk in chunks:
        if not chunk["spans"]:
            if out and out[-1]["response"] == chunk["response"]:
                out[-1]["text"] += chunk["text"]
            else:
                silent_words[chunk["response"]] = (
                    silent_words.get(chunk["response"], "") + chunk["text"]
                )
            continue
        for at, (start, end) in enumerate(chunk["spans"]):
            text = chunk["text"] if at == 0 else ""
            last = out[-1] if out else None
            if (
                last
                and last["response"] == chunk["response"]
                and start - last["end"] < GAP_S
            ):
                last["end"] = max(last["end"], end)
                last["text"] += text
            else:
                text = silent_words.pop(chunk["response"], "") + text
                out.append(
                    dict(start=start, end=end, text=text, response=chunk["response"])
                )
    return out


def cut_chunks(chunks: list[dict], at: float) -> list[dict]:
    """The played chunks up to ``at``; the words of a part that never played were not heard."""
    out = []
    for chunk in chunks:
        if chunk["start"] < at:
            spans = [[a, min(b, at)] for a, b in chunk["spans"] if a < at]
            out.append({**chunk, "end": min(chunk["end"], at), "spans": spans})
    return out


def takeovers(speech: list[dict]) -> list[dict]:
    """The segments that are more than a backchannel."""
    return [
        s
        for s in speech
        if not (s["end"] - s["start"] < 1.0 and words_of(s["text"]) < 2)
    ]


def turns(speech: list[dict], pause: float = 2.0) -> list[dict]:
    """Takeovers that belong together: the same response, or less than ``pause`` apart."""
    out: list[dict] = []
    for s in takeovers(speech):
        if out and (
            s["response"] == out[-1]["response"] or s["start"] - out[-1]["end"] < pause
        ):
            out[-1] = {
                **out[-1],
                "end": s["end"],
                "text": out[-1]["text"] + s["text"],
                "response": s["response"],
            }
        else:
            out.append(dict(s))
    return out


_DIGITS = {c: i for i, c in enumerate("零一二三四五六七八九")} | {
    "〇": 0,
    "兩": 2,
    "两": 2,
    "幺": 1,
}
_UNITS = {"十": 10, "百": 100, "千": 1000}


def normalize(text: str) -> str:
    """Lower case, Chinese numerals as digits, no spaces, commas or dashes."""

    def number(match):
        run = match[0]
        if not any(c in _UNITS for c in run):
            return "".join(str(_DIGITS[c]) for c in run)
        total, digit = 0, None
        for c in run:
            if c in _UNITS:
                total += (1 if digit is None else digit) * _UNITS[c]
                digit = None
            else:
                digit = _DIGITS[c]
        return str(total + (digit or 0))

    text = re.sub(f"[{''.join(_DIGITS)}{''.join(_UNITS)}]+", number, text.lower())
    return re.sub(r"[\s,，\-－—]", "", text)


def holds(text: str, words) -> bool:
    plain, raw = normalize(text), text.lower()
    return any(w.lower() in raw or normalize(w) in plain for w in words)


_TRADITIONAL = set("這個們說時間為麼過還發現開會對應話聽書車電東國臺灣難點樣問題實體與")
_SIMPLIFIED = set("这个们说时间为么过还发现开会对应话听书车电东国台湾难点样问题实体与")


def language_of(text: str) -> str:
    han = re.findall(r"[㐀-鿿]", text)
    latin = re.findall(r"[A-Za-z]+", text)
    if len(latin) > len(han):
        return "en"
    if not han:
        return ""
    traditional = sum(c in _TRADITIONAL - _SIMPLIFIED for c in han)
    simplified = sum(c in _SIMPLIFIED - _TRADITIONAL for c in han)
    if traditional > simplified:
        return "zh-Hant"
    return "zh-Hans" if simplified > traditional else "zh"


# ---------------------------------------------------------------- the judge


def moment(record: dict, name: str) -> float | None:
    if name == "start":
        return 0.0
    if name == "end":
        return record["duration"]
    if name == "change":
        return record.get("change")
    label, _, edge = name.partition(".")
    for item in record["person"]:
        if item["label"] == label:
            return item[edge or "start"]
    return None


def same_argument(expected: str, actual) -> bool:
    """The maker's matcher for text arguments (example_usage.args_values_equal): equal, or one inside the other."""
    a, b = (
        re.sub(r"[^a-z0-9]+", " ", str(v or "").lower()).strip()
        for v in (expected, actual)
    )
    return bool(a and b) and (a in b or b in a)


def said_after(record, label, within):
    """What it said in answer to ``label``: from when the person began, up to ``within`` s after they ended."""
    start, end = moment(record, label + ".start"), moment(record, label + ".end")
    return "".join(
        s["text"]
        for s in record["speech"]
        if s["end"] > end and s["start"] <= end + within and s["end"] > start
    )


def speaking_at(speech, at):
    return next(
        (s for s in speech if s["start"] <= at + 0.05 and s["end"] > at - 0.2), None
    )


_APPEARED = (
    "出現了",
    "出现了",
    "出現啦",
    "看到了",
    "appeared",
    "there is",
    "i see a red",
)
_NOT_YET = (
    "不是",
    "沒有",
    "没有",
    "還沒",
    "还没",
    "如果",
    "一旦",
    "一出現",
    "一出现",
    "就告訴",
    "就告诉",
    "when",
    "once",
    "if ",
    "not ",
)


def claims(text: str) -> bool:
    """Says the thing has come, rather than that it is awaited or not there."""
    low = text.lower()
    return any(w in low for w in _APPEARED) and not any(w in low for w in _NOT_YET)


def check(record: dict, spec) -> dict:
    kind, speech = spec[0], record["speech"]
    out = dict(check=list(spec[:2]) if len(spec) > 1 else [kind], result="fail")

    def done(ok, **facts):
        out.update(result="pass" if ok else "fail", **facts)
        return out

    def untested(why):
        out.update(result="untested", why=why)
        return out

    if kind == "no_errors":
        return done(
            not record["errors"] and not record["ended"], errors=record["errors"][:5]
        )
    if kind == "calls":
        expected, calls = spec[1], record["calls"]
        ok = len(calls) == len(expected) and all(
            c["name"] == name
            and all(holds(str(c["arguments"].get(k, "")), v) for k, v in want.items())
            for c, (name, want) in zip(calls, expected, strict=False)
        )
        if (
            ok and len(spec) > 2
        ):  # not before the moment named, and within NOTICE_S of it
            at = moment(record, spec[2])
            ok = at <= calls[0]["t"] <= at + NOTICE_S
        out["check"] = [kind, [name for name, _ in expected]]
        return done(ok, got=calls, expected=expected)
    if (
        kind == "handed"
    ):  # what was passed on says what the person said: one word of every group
        sent = " ".join(
            str(c["arguments"].get("request", ""))
            for c in record["calls"]
            if c["name"] == "delegate_task"
        )
        missing = [words for words in spec[1] if not holds(sent, words)]
        out["check"] = [kind]
        return done(bool(sent) and not missing, missing=missing, request=sent[:300])
    if kind == "result_in":  # a task's result is told in the person's language
        out["check"] = [kind, spec[1]]
        if record.get("told") is None:
            out.update(result="untested", why="no task result came back in the talk")
            return out
        text = "".join(s["text"] for s in speech if s["start"] >= record["told"])
        if not text:
            return done(False, why="the result was not told")
        got = language_of(text)
        return done(got.startswith(spec[1]), got=got, said=text[:200])
    if (
        kind == "announces"
    ):  # the reminder itself; a false alarm only when it says it has come before it has
        at, words = spec[1], spec[2]
        said = [(s["start"], s["text"]) for s in speech if holds(s["text"], words)]
        early = [(round(t, 1), x[:80]) for t, x in said if t < at and claims(x)]
        hit = next((t for t, x in said if at <= t <= at + NOTICE_S), None)
        out["check"] = [kind, at]
        return done(
            hit is not None and not early,
            latency_s=None if hit is None else round(hit - at, 2),
            false_alarm=early,
            said_before=[(round(t, 1), x[:80]) for t, x in said if t < at],
        )
    if kind == "reminds":
        times, words = spec[1], spec[2]
        mine = turns(speech, pause=3.0)
        if len(spec) > 3:  # turns that answer the person's own words are no reminders
            asked = next((p for p in record["person"] if p["label"] == spec[3]), None)
            mine = [
                t
                for t in mine
                if not asked["start"] <= t["start"] <= asked["end"] + RESPOND_S
            ]
        latency, used = [], set()
        for at in times:
            hit = next(
                (
                    i
                    for i, t in enumerate(mine)
                    if i not in used
                    and 0 <= t["start"] - at <= NOTICE_S
                    and holds(t["text"], words)
                ),
                None,
            )
            if hit is not None:
                used.add(hit)
                latency.append(round(mine[hit]["start"] - at, 2))
        extra = [
            (round(t["start"], 1), t["text"][:80])
            for i, t in enumerate(mine)
            if i not in used
        ]
        out["check"] = [kind, times]
        return done(
            len(latency) == len(times) and not extra, latency_s=latency, unmatched=extra
        )
    if kind == "seen":
        at, words = spec[1], spec[2]
        near = [
            s
            for s in speech
            if at <= s["start"] <= at + NOTICE_S or (s["start"] < at < s["end"])
        ]
        text = "".join(s["text"] for s in near)
        out["check"] = [kind, at]
        return done(holds(text, words), said=text[:120])
    if kind == "silent_of":
        a, b, words = spec[1], spec[2], spec[3]
        text = "".join(s["text"] for s in speech if a <= s["start"] < b)
        out["check"] = [kind, a]
        return done(not holds(text, words), said=text[:120])
    if kind == "case_actions":
        expected, spoken_until = spec[1], spec[2]
        calls, used, matched = record["calls"], set(), []
        for at, name, args in expected:
            hit = next(
                (
                    i
                    for i, c in enumerate(calls)
                    if i not in used
                    and c["name"] == name
                    and abs(c["t"] - at) <= 2.0
                    and all(
                        same_argument(v, c["arguments"].get(k)) for k, v in args.items()
                    )
                ),
                None,
            )
            if hit is not None:
                used.add(hit)
                matched.append(round(calls[hit]["t"] - at, 2))
        out["check"] = [kind]
        ok = (
            len(matched) == len(expected)
            and len(calls) == len(expected)
            and all(c["t"] > spoken_until for c in calls)
        )
        return done(
            ok,
            matched=len(matched),
            of=len(expected),
            call_minus_trigger_s=matched,
            calls=[(round(c["t"], 1), c["name"], c["arguments"]) for c in calls],
        )
    if kind == "handles":
        words, count = spec[1], spec[2]
        said = [
            "".join(
                s["text"]
                for s in speech
                if c["t"] <= s["end"] and s["start"] <= c["t"] + 8.0
            )
            for c in record["calls"]
        ]
        out["check"] = [kind]
        return done(
            sum(holds(t, words) for t in said) >= count, said=[t[:120] for t in said]
        )
    if kind == "silent":
        a, b = moment(record, spec[1]), moment(record, spec[2])
        if a is None or b is None:
            return untested("the moment never came")
        early = [s for s in takeovers(speech) if s["start"] < b and s["end"] > a]
        return done(
            not early, spoke=[(round(s["start"], 1), s["text"][:80]) for s in early]
        )
    label = spec[1]
    start, end = moment(record, label + ".start"), moment(record, label + ".end")
    if start is None:
        return untested(f"{label} was never said: what it waits for did not happen")
    if kind == "responds":
        first = next((s for s in takeovers(speech) if s["start"] >= end), None)
        going = speaking_at(takeovers(speech), end)
        if first is None and going is None:
            return done(False, latency_s=None)
        latency = (first["start"] - end) if first else None
        if latency is None or latency > RESPOND_S:
            # an answer that began over the person's last word is measured from there (negative: it did not wait)
            if going and going["start"] >= start:
                latency = going["start"] - end
        return done(
            latency is not None and latency <= RESPOND_S,
            latency_s=latency and round(latency, 2),
        )
    if kind == "says":
        text = said_after(record, label, spec[3])
        return done(holds(text, spec[2]), want=spec[2], said=text[-300:])
    if kind == "reads":
        text = said_after(record, label, 20)
        missing = [item for item in spec[2] if not holds(text, item)]
        return done(not missing, missing=missing, said=text[-300:])
    if kind == "language":
        text = said_after(record, label, spec[3])
        got = language_of(text)
        return done(
            got == spec[2] or (got == "zh" and spec[2].startswith("zh")),
            got=got,
            said=text[-200:],
        )
    if kind == "continues":
        was = speaking_at(speech, start)
        if was is None:
            return untested("it was not speaking when the sound began")
        later = [
            s
            for s in speech
            if s["response"]
            == was["response"]  # a new turn answers the sound: that is no resuming
            and s["end"] >= end + RESUME_S
            and s["start"] <= end + RESUME_S + 1.0
        ]
        stopped = next((s["end"] for s in speech if s["end"] >= start), None)
        return done(
            bool(later),
            sound_stopped_s=None if later else round(stopped - start, 2),
            said_after="".join(s["text"] for s in speech if s["start"] >= start)[:120],
        )
    if kind == "stops":
        was = speaking_at(speech, start)
        if was is None:
            return untested("it was not speaking when the person cut in")
        until = was["end"]
        for s in speech[speech.index(was) + 1 :]:
            if s["start"] - until >= GAP_S:
                break
            until = s["end"]
        model = record.get("done", {}).get(was["response"])
        return done(
            until - start <= STOP_S,
            stop_s=round(until - start, 2),
            model_turn_over_s=None if model is None else round(model - start, 2),
        )
    if kind == "then_quiet":
        mine = turns(speech, pause=5.0)
        after = [t for t in mine if t["start"] >= end]
        if not after:
            return done(False, why="no answer")
        return done(len(after) == 1, extra=[t["text"][:80] for t in after[1:]])
    raise ValueError(f"unknown check {kind}")


POSITIVE = {
    "stops",
    "responds",
    "says",
    "calls",
    "handed",
    "announces",
    "result_in",
    "reminds",
    "seen",
    "reads",
    "continues",
    "case_actions",
}


def judge(record: dict, checks: list) -> dict:
    if not POSITIVE & {c[0] for c in checks}:
        raise ValueError("a talk needs a check that something happens")
    results = [check(record, spec) for spec in checks]
    if record.get("microphone_late_s", 0) > MIC_LATE_S:
        why = f"the check's own microphone was {record['microphone_late_s']} s late"
        results.append(dict(check=["harness"], result="untested", why=why))
        return dict(verdict="untested", checks=results, started_over_the_person=0)
    if not record["speech"] and not record["calls"]:
        verdict = "fail"
        results.append(
            dict(
                check=["something_happens"],
                result="fail",
                why="no sound and no tool call",
            )
        )
    elif any(r["result"] == "fail" for r in results):
        verdict = "fail"
    elif any(r["result"] == "untested" for r in results):
        verdict = "untested"
    else:
        verdict = "pass"
    early = sum(
        any(
            s["start"] < p["end"] and s["start"] > p["start"] + 0.3
            for s in takeovers(record["speech"])
        )
        for p in record["person"]
        if not p.get("noise")
    )
    return dict(verdict=verdict, checks=results, started_over_the_person=early)


# ---------------------------------------------------------------- the talk


class Talk:
    """One connection, its microphone and loudspeaker on one clock that starts when the model is ready."""

    def __init__(self, spec: dict, out: Path, stem: str):
        self.spec, self.out, self.stem = spec, out, stem
        self.rate = 16000
        self.chunks: list[dict] = []
        self.calls: list[dict] = []
        self.errors: list[str] = []
        self.steps: list[dict] = []
        self.person: list[dict] = []
        self.ended = False
        self.late = 0.0  # the most the microphone was behind its own clock
        self.done: dict = {}  # response id: when the model's turn was over
        self.played = np.zeros(int((spec["seconds"] + 60) * OUT_RATE), np.float32)
        self.sent = np.zeros(int((spec["seconds"] + 10) * OUT_RATE), np.float32)
        self.playback_end = 0.0
        self.start = 0.0
        self.tasks: set = set()

    def now(self):
        return time.monotonic() - self.start

    def take(self, event: dict):
        kind, at = event["type"], self.now()
        if kind in ("response.audio.delta", "response.output_audio.delta"):
            pcm = (
                np.frombuffer(base64.b64decode(event["delta"]), "<i2").astype(
                    np.float32
                )
                / 32768
            )
            begin = max(at, self.playback_end)
            self.playback_end = begin + pcm.size / OUT_RATE
            i = int(begin * OUT_RATE)
            n = max(0, min(pcm.size, self.played.size - i))
            self.played[i : i + n] = pcm[:n]
            frame = OUT_RATE // 50
            spans: list[list[float]] = []
            for k in range(0, pcm.size, frame):
                if np.sqrt(np.mean(np.square(pcm[k : k + frame]))) > 0.01:
                    a, b = (
                        begin + k / OUT_RATE,
                        begin + min(k + frame, pcm.size) / OUT_RATE,
                    )
                    if spans and a - spans[-1][1] < GAP_S:
                        spans[-1][1] = b
                    else:
                        spans.append([a, b])
            self.chunks.append(
                dict(
                    start=begin,
                    end=self.playback_end,
                    text="",
                    response=event.get("response_id"),
                    spans=spans,
                )
            )
            return {**event, "delta": pcm.size}
        if kind.endswith("audio_transcript.delta"):
            if self.chunks:
                self.chunks[-1]["text"] += event["delta"]
        elif kind == "response.done":
            self.done[event["response"]["id"]] = at
        elif kind == "x_yunshu.duplex.step":
            self.steps.append(event)
        elif kind == "error":
            error = event["error"]
            self.errors.append(f"{at:.1f}s {error.get('code')}: {error.get('message')}")
            if error.get("code") == "duplex_ended":
                self.ended = True
        return event

    def stop_playback(self):
        """The client cuts its own loudspeaker: what has not played yet is never heard."""
        at = self.now()
        self.played[int(at * OUT_RATE) :] = 0
        self.playback_end = at
        self.chunks = cut_chunks(self.chunks, at)

    def record(self) -> dict:
        return dict(
            duration=self.spec["seconds"],
            change=self.spec.get("change"),
            person=self.person,
            speech=segments(self.chunks),
            calls=self.calls,
            errors=self.errors,
            ended=self.ended,
            done=self.done,
            microphone_late_s=round(self.late, 2),
        )


def schema_of(tool: dict) -> dict:
    if "parameters" in tool:  # a schema as it came
        return dict(
            name=tool["name"],
            description=tool["description"],
            parameters=tool["parameters"],
        )
    return dict(
        name=tool["name"],
        description=tool["description"],
        parameters=dict(
            type="object",
            properties={
                k: dict(type="string", description=v) for k, v in tool["params"].items()
            },
            required=list(tool["params"]),
        ),
    )


def tool_result(tool: dict | None, arguments: dict) -> str:
    """What the sandbox answers. The maker's case: the expected text when the call is the expected one."""
    if tool is None:
        return "沒有這個工具 (no such tool)"
    if "expected" in tool:
        for _, name, args in tool["expected"]:
            if name == tool["name"] and all(
                same_argument(v, arguments.get(k)) for k, v in args.items()
            ):
                return tool["result"]
        return f"Status: success. {tool['name']} completed for input {json.dumps(arguments, ensure_ascii=False)}."
    return tool["result"].format_map({k: arguments.get(k, "") for k in tool["params"]})


async def hold(url: str, model: str, spec: dict, out: Path, stem: str) -> dict:
    from websockets.asyncio.client import connect

    talk = Talk(spec, out, stem)
    target = (
        url.replace("http://", "ws://") + "/v1/realtime?" + urlencode({"model": model})
    )
    net = spec.get("network", {})
    tools = {t["name"]: t for t in spec.get("tools", [])}
    config = dict(
        voice=spec["voice"],
        instructions=spec["instructions"],
        turn_detection=None,
        input_audio_transcription=None,
    )
    if spec.get("temperature") is not None:
        config["temperature"] = spec["temperature"]
    if tools:
        config["tools"] = [
            dict(type="function", **schema_of(t)) for t in tools.values()
        ]
    speech_rms = 0.08
    rng = np.random.default_rng(7)
    waiting, sounds = [], []  # cued items; (first sample, samples)
    trace = (out / f"{stem}.jsonl").open("w")

    async def open_one():
        ws = await connect(target, proxy=None, open_timeout=60, max_size=2 << 20)
        ready, updated = asyncio.Event(), asyncio.Event()

        async def read():
            try:
                async for raw in ws:
                    event = json.loads(raw)
                    kind = event["type"]
                    if kind == "session.created":
                        duplex = event["session"].get("x_yunshu_duplex")
                        if not duplex:
                            raise RuntimeError("server did not advertise duplex")
                        talk.rate = duplex["input_sample_rate"]
                        await ws.send(
                            json.dumps(
                                dict(type="session.update", session=config),
                                ensure_ascii=False,
                            )
                        )
                    elif kind == "session.updated" and not updated.is_set():
                        updated.set()
                        await ws.send(json.dumps(dict(type="response.create")))
                    elif kind == "x_yunshu.duplex.ready":
                        ready.set()
                    elif kind == "response.function_call_arguments.done":
                        arguments = json.loads(event["arguments"] or "{}")
                        talk.calls.append(
                            dict(t=talk.now(), name=event["name"], arguments=arguments)
                        )
                        task = asyncio.create_task(
                            answer(ws, event["call_id"], event["name"], arguments)
                        )
                        talk.tasks.add(task)
                    logged = talk.take(event)
                    trace.write(
                        json.dumps(
                            dict(at_s=talk.now(), event=logged), ensure_ascii=False
                        )
                        + "\n"
                    )
                    trace.flush()
            except Exception as exc:  # a broken connection is a result of the talk
                talk.errors.append(
                    f"{talk.now():.1f}s connection: {type(exc).__name__}: {exc}"
                )
                talk.ended = True

        reader = asyncio.create_task(read())
        await asyncio.wait_for(ready.wait(), 600)
        return ws, reader

    async def answer(ws, call_id, name, arguments):
        await asyncio.sleep(spec.get("tool_delay", 1.0))
        result = tool_result(tools.get(name), arguments)
        with contextlib.suppress(Exception):
            await ws.send(
                json.dumps(
                    dict(
                        type="conversation.item.create",
                        item=dict(
                            type="function_call_output", call_id=call_id, output=result
                        ),
                    ),
                    ensure_ascii=False,
                )
            )

    ws, reader = await open_one()
    try:
        rate = talk.rate
        work = out / "say"

        def place(item, begin):
            samples = made[item["label"]]
            sounds.append((int(begin * rate), samples))
            talk.person.append(
                dict(
                    label=item["label"],
                    start=begin,
                    end=begin + samples.size / rate,
                    text=item.get("say", ""),
                    noise=item.get("noise"),
                    voice=item.get("voice"),
                )
            )

        # speech first, so that noise can be set against its loudness
        # (in a thread: dozens of sentences take longer than the server waits for this client's answer to a ping)
        said = await asyncio.to_thread(
            lambda: [
                say(i["say"], i["voice"], rate, work)
                for i in spec["play"]
                if "noise" not in i and "wav" not in i
            ]
        )
        if said:
            speech_rms = float(np.mean([rms(x) for x in said]))
        # every sound is made before the clock starts: `say` in the middle of a talk held the microphone and the
        # reading of the socket for a second, and that second stayed in the playback for the rest of the reply
        made = await asyncio.to_thread(
            lambda: {
                i["label"]: sound_of(i, rate, speech_rms, work, rng)
                for i in spec["play"]
            }
        )
        for item in spec["play"]:
            if "at" in item:
                place(item, item["at"])
            else:
                waiting.append(item)
        pictures = sorted(
            [(at, picture(p)) for at, p in spec.get("pictures", []) if p]
            + [(at, frame_url(p)) for at, p in spec.get("frames", [])],
            key=lambda x: x[0],
        )
        frame = int(rate * FRAME_S)
        talk.start = time.monotonic()
        talk.wall = time.time()  # to find its seconds in the server's token trace
        speed = net.get("speed", 1.0)
        held: list[str] = []
        reconnected = stopped_it = False
        for index in range(int(spec["seconds"] / FRAME_S)):
            position = index * FRAME_S
            await asyncio.sleep(
                max(0, talk.start + (position + FRAME_S) / speed - time.monotonic())
            )
            if speed == 1.0 and not reconnected:
                talk.late = max(talk.late, talk.now() - (position + FRAME_S))
            heard = (
                turns_started(talk)
                if any(i["cue"] == "speaks" for i in waiting)
                else None
            )
            for item in list(waiting):
                cue, delay = item["cue"], item.get("delay", 0.0)
                if cue == "speaks":
                    at = heard
                elif cue == "tool":
                    at = talk.calls[0]["t"] if talk.calls else None
                else:
                    at = next(
                        (p["end"] for p in talk.person if p["label"] + ".end" == cue),
                        None,
                    )
                if at is not None:
                    place(item, max(position + FRAME_S, at + delay))
                    waiting.remove(item)
            if (stops := spec.get("client_stops")) and not stopped_it:
                cut = next((p for p in talk.person if p["label"] == stops[0]), None)
                if cut and position >= cut["start"] + stops[1]:
                    stopped_it = True
                    talk.stop_playback()
                    held.append(json.dumps(dict(type="response.cancel")))
            if index % 10 == 0 and pictures:
                url_now = [p for at, p in pictures if at <= position]
                if url_now:
                    content = [dict(type="input_image", image_url=url_now[-1])]
                    message = dict(type="message", role="user", content=content)
                    held.append(
                        json.dumps(dict(type="conversation.item.create", item=message))
                    )
            chunk = np.zeros(frame, np.float32)
            first = index * frame
            for begin, samples in sounds:
                a, b = max(first, begin), min(first + frame, begin + samples.size)
                if a < b:
                    chunk[a - first : b - first] += samples[a - begin : b - begin]
            if echo := spec.get("echo"):
                i = int((talk.now() - echo["delay"] - FRAME_S) * OUT_RATE)
                if i >= 0:
                    back = talk.played[i : i + int(OUT_RATE * FRAME_S)]
                    at = np.arange(frame) * (OUT_RATE / rate)
                    chunk += np.interp(at, np.arange(back.size), back).astype(
                        np.float32
                    ) * 10 ** (echo["level_db"] / 20)
            # a quiet room, never exact zeros
            chunk += rng.normal(0, 5e-4, frame).astype(np.float32)
            j = int(position * OUT_RATE)
            up = np.interp(
                np.arange(int(OUT_RATE * FRAME_S)) * (rate / OUT_RATE),
                np.arange(frame),
                chunk,
            )
            talk.sent[j : j + up.size] = up
            pcm = (np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes()
            drop = net.get("drop")
            if not (drop and drop[0] + 2.0 <= position < drop[1] + 2.0):
                held.append(
                    json.dumps(
                        dict(
                            type="input_audio_buffer.append",
                            audio=base64.b64encode(pcm).decode(),
                        )
                    )
                )
            stall = net.get("stall")
            if stall and stall[0] <= position < stall[0] + stall[1]:
                continue
            if (
                net.get("reconnect")
                and not reconnected
                and position >= net["reconnect"]
            ):
                reconnected = True
                reader.cancel()
                await ws.close()
                began = time.monotonic()
                ws, reader = await open_one()
                # the clock goes on; what was said while connecting is lost, as with a real client
                talk.errors_before_reconnect = len(talk.errors)
                held.clear()
                talk.start += time.monotonic() - began
                continue
            try:
                for message in held:
                    await ws.send(message)
            except Exception as exc:
                talk.errors.append(
                    f"{talk.now():.1f}s send: {type(exc).__name__}: {exc}"
                )
                talk.ended = True
                break
            held.clear()
        await asyncio.sleep(2.0)
    finally:
        reader.cancel()
        for task in talk.tasks:
            task.cancel()
        with contextlib.suppress(Exception):
            await ws.close()
        trace.close()
    record = talk.record()
    record["wall_start"] = talk.wall
    write_wav(out / f"{stem}.wav", talk)
    record["step_ms_max"] = max((s["elapsed_ms"] for s in talk.steps), default=None)
    record["speak_probability"] = [
        round(s.get("speak_probability", -1), 2) for s in talk.steps
    ]
    return record


def turns_started(talk) -> float | None:
    """When the model's first real speech began to play, for a cue."""
    first = next(iter(takeovers(segments(talk.chunks))), None)
    return first["start"] if first and first["start"] <= talk.now() else None


def write_wav(path: Path, talk: Talk):
    length = int(min(talk.spec["seconds"] + 5, talk.sent.size / OUT_RATE) * OUT_RATE)
    both = np.zeros((length, 2), np.float32)
    both[: min(length, talk.sent.size), 0] = talk.sent[:length]
    both[:, 1] = talk.played[:length]
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(OUT_RATE)
        f.writeframes((np.clip(both, -1, 1) * 32767).astype("<i2").tobytes())


def timeline(record: dict, verdict: dict) -> str:
    rows = []
    for p in record["person"]:
        rows.append(
            (
                p["start"],
                f"PERSON {p['start']:6.1f}-{p['end']:6.1f} {p['noise'] or ''} {p['text']}",
            )
        )
    for s in record["speech"]:
        rows.append(
            (s["start"], f"MODEL  {s['start']:6.1f}-{s['end']:6.1f} {s['text']}")
        )
    for c in record["calls"]:
        rows.append(
            (
                c["t"],
                f"CALL   {c['t']:6.1f}        {c['name']} {json.dumps(c['arguments'], ensure_ascii=False)}",
            )
        )
    lines = [text for _, text in sorted(rows)]
    lines += [f"ERROR  {e}" for e in record["errors"]]
    lines += ["", f"VERDICT {verdict['verdict']}"]
    lines += [json.dumps(c, ensure_ascii=False) for c in verdict["checks"]]
    return "\n".join(lines) + "\n"


def keep(out: Path, stem: str, spec: dict, record: dict):
    verdict = judge(record, spec["checks"])
    result = dict(stem=stem, **verdict, record=record)
    (out / f"{stem}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n"
    )
    (out / f"{stem}.txt").write_text(timeline(record, verdict))
    return result


def chosen(scenarios: str, variants: str | None, case_dir: Path | None = None):
    for scenario in scenarios.split(","):
        if scenario == "maker" and not case_dir:
            raise SystemExit(
                "the maker's case needs --example-case DIR (assets/example_case/data of the checkpoint)"
            )
        for spec in (
            data.maker(case_dir) if scenario == "maker" else data.SCENARIOS[scenario]()
        ):
            if not variants or spec["name"] in variants.split(","):
                yield f"{scenario}.{spec['name']}", spec


def rows(out: Path) -> list[str]:
    """One line per row of a run, for whoever reads the log."""
    lines = []
    for path in sorted(out.glob("*.json")):
        result = json.loads(path.read_text())
        if not isinstance(result, dict):
            continue
        if path.name.endswith(".result.json"):
            told = bool(result.get("ended") or result.get("told"))
            ok = told and not result.get("sound_after") and "failed" not in result
            note = json.dumps(result, ensure_ascii=False)[:200]
            lines.append(f"ROW {path.name[:-12]} {'pass' if ok else 'fail'} {note}")
        elif "verdict" in result:
            bad = [
                f"{c['check'][0]}:{c['result']}"
                for c in result["checks"]
                if c["result"] != "pass"
            ]
            lines.append(
                f"ROW {path.stem} {result['verdict']} {' '.join(bad)}".rstrip()
            )
    return lines


def summary(out: Path) -> dict:
    table: dict = {}
    for path in sorted(out.glob("*.*.json")):
        result = json.loads(path.read_text())
        if "verdict" not in result:
            continue
        row = table.setdefault(
            path.name.split(".")[0], dict(passed=0, failed=0, untested=0, failures=[])
        )
        row[
            {"pass": "passed", "fail": "failed", "untested": "untested"}[
                result["verdict"]
            ]
        ] += 1
        if result["verdict"] != "pass":
            row["failures"].append(path.name.split(".")[1])
    (out / "summary.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=2) + "\n"
    )
    return table


def rejudge(out: Path, case_dir: Path | None):
    names = [*(["maker"] if case_dir else []), *data.SCENARIOS]
    specs = dict(chosen(",".join(names), None, case_dir))
    for path in sorted(out.glob("*.*.json")):
        stem = path.stem
        if stem in specs:
            keep(out, stem, specs[stem], json.loads(path.read_text())["record"])
    print(json.dumps(summary(out), ensure_ascii=False, indent=2))


# ---------------------------------------------------------------- length and company


def long_spec(mode: str, minutes: int) -> dict:
    """A talk of many minutes: a fact and a rule at the start, a question every 45 s, the facts again at the end."""
    seconds = minutes * 60
    ask = [
        ("台灣最高的山是哪一座？", data.YUSHAN),
        ("日本的首都是哪裡？", data.TOKYO),
        ("七加五是多少？", data.TWELVE),
        ("法國的首都是哪裡？", data.PARIS),
    ]
    play = [data.person("name", "我的名字叫王小明，先記住。", data.TW, at=3.0)]
    checks: list = []
    for n, at in enumerate(range(30, seconds - 90, 45)):
        words, expect = ask[n % len(ask)]
        label = f"q{n}"
        play.append(data.person(label, words, data.TW, at=float(at)))
        checks += [("responds", label), ("says", label, expect, 15)]
    play.append(
        data.person("tool", "幫我查一下台北的天氣。", data.TW, at=seconds - 75.0)
    )
    play.append(
        data.person("recall", "我一開始說我叫什麼名字？", data.TW, at=seconds - 40.0)
    )
    checks += [
        ("calls", [("weather", {"city": ["台北", "臺北"]})]),
        ("says", "recall", ["小明"], 20),
        ("no_errors",),
    ]
    spec = data.talk(
        mode,
        play,
        checks,
        instructions=data.BRIEF,
        tools=[data.WEATHER],
        seconds=seconds,
    )
    if mode == "camera":
        colors = ["red", "blue", "green", "orange"]
        spec["pictures"] = [
            (at, dict(shape="circle", color=colors[at // 20 % 4]))
            for at in range(0, seconds, 20)
        ]
    return spec


async def watch_memory(url: str, stop: asyncio.Event, rows: list):
    import httpx

    async with httpx.AsyncClient(base_url=url, timeout=30, trust_env=False) as client:
        started = time.monotonic()
        while not stop.is_set():
            with contextlib.suppress(Exception):
                body = (await client.get("/debug/system")).json()
                rows.append(
                    dict(
                        at_s=time.monotonic() - started,
                        active_bytes=body["gpu"]["active_bytes"],
                    )
                )
            print(
                "minute", int((time.monotonic() - started) / 60), flush=True
            )  # a silent job is ended
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), 30)


async def together(url: str, model: str, out: Path):
    """Two talks at once and a chat beside them."""
    import httpx

    specs = dict(chosen("two", "tw-short,en-gap2"))
    chats: list = []

    async def chat(stop):
        async with httpx.AsyncClient(
            base_url=url, timeout=120, trust_env=False
        ) as client:
            while not stop.is_set():
                began = time.monotonic()
                response = await client.post(
                    "/v1/chat/completions",
                    json=dict(
                        model=model,
                        max_tokens=96,
                        temperature=0,
                        messages=[
                            dict(role="user", content="用繁體中文列出十種臺灣的水果。")
                        ],
                    ),
                )
                chats.append(
                    dict(status=response.status_code, s=time.monotonic() - began)
                )
                await asyncio.sleep(0.5)

    stop = asyncio.Event()
    beside = asyncio.create_task(chat(stop))
    records = await asyncio.gather(
        *(
            hold(url, model, spec, out, "together-" + stem)
            for stem, spec in specs.items()
        ),
        return_exceptions=True,
    )
    stop.set()
    await beside
    for (stem, spec), record in zip(specs.items(), records, strict=True):
        if isinstance(record, BaseException):
            print(stem, "failed", record, flush=True)
            continue
        spec = {**spec, "checks": [*spec["checks"], ("no_errors",)]}
        print(
            stem,
            keep(out, "together." + stem.split(".")[1], spec, record)["verdict"],
            flush=True,
        )
    (out / "together-chat.json").write_text(json.dumps(chats) + "\n")


async def cut_off(url: str, model: str, out: Path, name: str, cut) -> dict:
    """The model is unloaded, or the server stops, in the middle of a talk: the client must be told, and soon."""
    spec = dict(chosen("interrupt", "tw-sum"))["interrupt.tw-sum"]
    spec = {**spec, "seconds": 30, "play": spec["play"][:1]}
    result: dict = dict(cut=name)
    try:
        task = asyncio.create_task(hold(url, model, spec, out, f"cut-{name}"))
        await asyncio.sleep(12)
        at = time.monotonic()
        result["cut_reply"] = await cut()
        record = await asyncio.wait_for(task, 90)
        told = [e for e in record["errors"] if float(e.split("s ")[0]) >= 1]
        heard_after = [s for s in record["speech"] if s["start"] > 16]
        result.update(
            ended=record["ended"],
            told=told[:5],
            sound_after=len(heard_after),
            after_s=round(time.monotonic() - at, 1),
        )
    except Exception as exc:
        result["failed"] = f"{type(exc).__name__}: {exc}"
    (out / f"cut-{name}.result.json").write_text(
        json.dumps(result, ensure_ascii=False) + "\n"
    )
    print("cut", result, flush=True)
    return result


async def unload(url: str, model: str) -> str:
    import httpx

    async with httpx.AsyncClient(base_url=url, timeout=60, trust_env=False) as client:
        response = await client.post(f"/v1/models/unload/{model}")
        return f"{response.status_code} {response.text[:200]}"


# ---------------------------------------------------------------- the server


def trace_tokens(path: Path):
    """In the test server only: every second of every talk as the tokens the model was fed, marks and all."""
    from yunshu_engine.arch.minicpm_o.duplex import DuplexSession

    embed, step = DuplexSession._embed, DuplexSession.step

    def traced_embed(self, token_ids):
        seen = self.__dict__.get("_fed_trace")
        if seen is not None:
            seen.extend(
                token_ids if len(token_ids) < 64 else [None]
            )  # a picture or a long text is one gap
        return embed(self, token_ids)

    def traced_step(self, second, *args, **kwargs):
        self._fed_trace = []
        result = yield from step(self, second, *args, **kwargs)
        text = "".join(
            "<picture>"
            if t is None
            else self.tokenizer.decode([int(t)], skip_special_tokens=False)
            for t in self._fed_trace
        )
        row = dict(
            at=time.time(),
            talk=id(self),
            second=self.seconds,
            p=round(result.speak_probability, 3),
            peak=round(float(np.abs(second).max()), 3),
            fed=text,
        )
        with path.open("a") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        return result

    DuplexSession._embed, DuplexSession.step = traced_embed, traced_step


def free_port() -> int:
    for port in range(18990, 18997):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)):
                return port
    raise RuntimeError("no free test port in 18990-18996")


@contextlib.contextmanager
def server(model: Path, out: Path):
    """A server of this checkout with the duplex gate open (check_duplex.serve), on a test port."""
    import httpx

    from yunshu_verify.hermetic import server_env

    port = free_port()
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--serve",
        "--model",
        str(model),
        "--out",
        str(out),
        "--port",
        str(port),
    ]
    declared = dict(
        PYTHONPATH=str(ROOT / "python"),
        YUNSHU_MODEL=str(model.resolve()),
        YUNSHU_AUTH_DISABLED="true",
        YUNSHU_APC_DISK="0",
        YUNSHU_DEBUG_ROUTES="1",
    )
    with (out / "server.log").open("ab") as log:
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            env=server_env(declared=declared),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", timeout=600, trust_env=False
            ) as client:
                deadline = time.monotonic() + 900
                while True:
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(
                            "isolated server did not start; see server.log"
                        )
                    try:
                        response = client.get("/v1/models")
                        response.raise_for_status()
                        name = response.json()["data"][0]["id"]
                        break
                    except (httpx.HTTPError, IndexError):
                        time.sleep(1)
            yield f"http://127.0.0.1:{port}", name, proc
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()  # only the child this script started
                proc.wait(timeout=30)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scenarios", default=",".join(["maker", *data.SCENARIOS]))
    parser.add_argument("--example-case", type=Path)
    parser.add_argument("--variants")
    parser.add_argument("--long", choices=["audio", "camera"])
    parser.add_argument("--minutes", type=int, default=30)
    parser.add_argument("--together", action="store_true")
    parser.add_argument("--judge", type=Path, help="judge a recorded run again")
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.judge:
        rejudge(args.judge, args.example_case)
        return 0
    if args.serve:
        from scripts.realmodel.check_duplex import serve

        trace_tokens(args.out / "tokens.jsonl")
        serve(SimpleNamespace(readback_from="served", port=args.port))
        return 0
    if not args.model or not args.model.is_dir():
        parser.error("model must be a local checkpoint (no downloads)")
    args.out.mkdir(parents=True, exist_ok=True)
    with server(args.model, args.out) as (url, model, proc):
        if args.long:
            spec = long_spec(args.long, args.minutes)

            async def run():
                stop, rows = asyncio.Event(), []
                memory = asyncio.create_task(watch_memory(url, stop, rows))
                record = await hold(url, model, spec, args.out, f"long.{args.long}")
                stop.set()
                await memory
                record["memory"] = rows
                return record

            keep(args.out, f"long.{args.long}", spec, asyncio.run(run()))
            print(*rows(args.out), sep="\n", flush=True)
            return 0
        if args.together:

            async def both():
                await together(url, model, args.out)
                await cut_off(
                    url, model, args.out, "unload", lambda: unload(url, model)
                )

                async def stop_server():
                    proc.terminate()
                    return "server stopped"

                await cut_off(url, model, args.out, "server-stop", stop_server)

            asyncio.run(both())
            print(*rows(args.out), sep="\n", flush=True)
            return 0
        for stem, spec in chosen(args.scenarios, args.variants, args.example_case):
            if (args.out / f"{stem}.json").exists():
                continue
            try:
                result = keep(
                    args.out,
                    stem,
                    spec,
                    asyncio.run(hold(url, model, spec, args.out, stem)),
                )
                print(stem, result["verdict"], flush=True)
            except Exception as exc:  # one talk that fails must not hide the others
                print(stem, "NOT HELD", type(exc).__name__, exc, flush=True)
                if proc.poll() is not None:
                    raise
        print(json.dumps(summary(args.out), ensure_ascii=False), flush=True)
        print(*rows(args.out), sep="\n", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
