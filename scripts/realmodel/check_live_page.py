"""The console's live page against a real engine, in a real browser with a microphone and a camera fed from files.

    check_live_page.py --model CHECKPOINT --frontend DIR --out RUN

``DIR`` is the console's frontend directory, built, with browser-real/duplex.mjs. The talks and what counts as passed
are check_live_conversation.py's; what is judged is what the page played. Each talk writes a WAV of both sides, the
page's log, screenshots and the verdict, and the time the page took to lower and to stop its sound when the person cut in.
Run through gpuq. Never connects to an external server.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from scripts.realmodel import check_live_conversation as live  # noqa: E402

RATE = 48000  # the fake microphone file
LEAD = 6.0  # seconds before the first word: the page is still opening the talk


def y4m(path: Path, pictures: list, seconds: float):
    """One frame a second, 640 x 480, of the scenario's drawn pictures, as Chrome's fake camera reads them."""
    from PIL import Image

    with path.open("wb") as out:
        out.write(b"YUV4MPEG2 W640 H480 F1:1 Ip A1:1 C420jpeg\n")
        for second in range(int(seconds)):
            shown = [spec for at, spec in pictures if at + LEAD <= second]
            url = live.picture(shown[-1] if shown else dict(color="white"))
            raw = base64.b64decode(url.split(",", 1)[1])
            tmp = path.with_suffix(".jpg")
            tmp.write_bytes(raw)
            with Image.open(tmp) as image:
                y, cb, cr = image.convert("YCbCr").split()
                half = (320, 240)
                out.write(
                    b"FRAME\n"
                    + y.tobytes()
                    + cb.resize(half).tobytes()
                    + cr.resize(half).tobytes()
                )


def inputs(spec: dict, out: Path, name: str):
    """The microphone file and when the person speaks in it. A cue on the model is given a fixed delay here."""
    rng = np.random.default_rng(7)
    total = spec["seconds"] + LEAD
    mic = rng.normal(0, 5e-4, int(total * RATE)).astype(np.float32)
    person, ends = [], {}
    for item in spec["play"]:
        samples = live.sound_of(item, RATE, 0.08, out / "say", rng)
        if "at" in item:
            start = item["at"] + LEAD
        elif item["cue"] == "speaks":
            start = ends[spec["play"][0]["label"]] + 3.0 + item.get("delay", 0.0)
        else:
            start = ends[item["cue"].split(".")[0]] + item.get("delay", 0.0)
        a = int(start * RATE)
        b = min(mic.size, a + samples.size)
        mic[a:b] += samples[: b - a]
        ends[item["label"]] = start + samples.size / RATE
        person.append(
            dict(
                label=item["label"],
                start=start,
                end=ends[item["label"]],
                text=item.get("say", ""),
                noise=item.get("noise"),
                voice=item.get("voice"),
            )
        )
    path = out / f"{name}-microphone.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(mic, -1, 1) * 32767).astype("<i2").tobytes())
    return path, person, mic


def judged(
    page: dict, person: list, spec: dict, mic: np.ndarray, out: Path, name: str
) -> dict:
    log = page.get("log") or []
    first = next(
        (
            x["t"]
            for x in log
            if x.get("sent", {}).get("type") == "input_audio_buffer.append"
        ),
        None,
    )
    if first is None:
        return dict(
            verdict="fail", why="the page never sent sound", errors=page["errors"]
        )
    chunks, calls, errors, gains = [], [], list(page["errors"]), []
    played = np.zeros(int((spec["seconds"] + LEAD + 30) * live.OUT_RATE), np.float32)
    text_of_response: list = []
    ended = False
    for row in log:
        t = row["t"] - first
        if "play" in row:
            pcm = np.frombuffer(base64.b64decode(row["play"]["pcm"]), "<f4")
            at = row["play"]["at"] - first
            i = max(0, int(at * live.OUT_RATE))
            played[i : i + pcm.size] = pcm[: max(0, played.size - i)]
            spans = []
            frame = live.OUT_RATE // 50
            for k in range(0, pcm.size, frame):
                if np.sqrt(np.mean(np.square(pcm[k : k + frame]))) > 0.01:
                    a, b = (
                        at + k / live.OUT_RATE,
                        at + min(k + frame, pcm.size) / live.OUT_RATE,
                    )
                    if spans and a - spans[-1][1] < live.GAP_S:
                        spans[-1][1] = b
                    else:
                        spans.append([a, b])
            chunks.append(
                dict(
                    start=at,
                    end=at + pcm.size / live.OUT_RATE,
                    text="",
                    response=text_of_response[-1] if text_of_response else None,
                    spans=spans,
                )
            )
        elif "flush" in row:
            chunks = live.cut_chunks(chunks, t)
            played[max(0, int(t * live.OUT_RATE)) :] = 0
        elif "gain" in row:
            gains.append((t, row["gain"]))
        elif got := row.get("got"):
            kind = got["type"]
            if kind == "response.created":
                text_of_response.append(got["response"]["id"])
            elif kind.endswith("audio_transcript.delta") and chunks:
                chunks[-1]["text"] += got["delta"]
            elif kind == "response.function_call_arguments.done":
                calls.append(
                    dict(
                        t=t,
                        name=got["name"],
                        arguments=json.loads(got["arguments"] or "{}"),
                    )
                )
            elif kind == "error":
                errors.append(
                    f"{t:.1f}s {got['error'].get('code')}: {got['error'].get('message')}"
                )
                ended |= got["error"].get("code") == "duplex_ended"
    # the microphone file starts when the page starts to capture, which is when it first sends
    record = dict(
        duration=spec["seconds"] + LEAD,
        change=spec.get("change") and spec["change"] + LEAD,
        person=person,
        speech=live.segments(chunks),
        calls=calls,
        errors=errors,
        ended=ended,
    )
    checks = [list(c) for c in spec["checks"]]
    for c in checks:  # moments given in seconds move with the lead
        if c[0] == "reminds":
            c[1] = [t + LEAD for t in c[1]]
    verdict = live.judge(record, checks)
    # the page only lowers its sound when the person cuts in: how long after their first word
    lowered, silent = {}, {}
    for p in person[1:]:
        hit = next((t for t, g in gains if g < 1 and t >= p["start"]), None)
        going = live.speaking_at(record["speech"], p["start"])
        if going:
            lowered[p["label"]] = None if hit is None else round(hit - p["start"], 3)
            flush = next(
                (
                    row["t"] - first
                    for row in log
                    if "flush" in row and row["t"] - first >= p["start"]
                ),
                None,
            )
            silent[p["label"]] = None if flush is None else round(flush - p["start"], 3)
    length = int((spec["seconds"] + LEAD) * live.OUT_RATE)
    both = np.zeros((length, 2), np.float32)
    at = np.arange(length) * (RATE / live.OUT_RATE)
    both[:, 0] = np.interp(at, np.arange(mic.size), mic)
    both[:, 1] = played[:length]
    with wave.open(str(out / f"{name}-both.wav"), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(live.OUT_RATE)
        f.writeframes((np.clip(both, -1, 1) * 32767).astype("<i2").tobytes())
    (out / f"{name}.txt").write_text(live.timeline(record, verdict))
    return dict(
        **verdict,
        page_lowered_after_s=lowered,
        page_stopped_after_s=silent,
        errors=errors[:5],
        shots=page["shots"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--frontend", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--talks", default="interrupt,backchannel,pause.tw-sum,watch.tw-red"
    )
    args = parser.parse_args(argv)
    if not args.model.is_dir():
        parser.error("model must be a local checkpoint (no downloads)")
    args.out.mkdir(parents=True, exist_ok=True)
    specs = dict(live.chosen("pause,interrupt,backchannel,watch", None))
    names = [
        n
        for t in args.talks.split(",")
        for n in (specs if "." not in t else [t])
        if n == t or n.startswith(t + ".")
    ]
    port = 18995
    results = {}
    with live.server(args.model, args.out) as (url, model, _proc):
        env = {**os.environ, "VITE_CONSOLE_PROXY": url}
        preview = subprocess.Popen(
            [
                str(args.frontend / "node_modules/.bin/vite"),
                "preview",
                "--port",
                str(port),
                "--strictPort",
            ],
            cwd=args.frontend,
            env=env,
            stdout=(args.out / "preview.log").open("w"),
            stderr=subprocess.STDOUT,
        )
        try:
            time.sleep(8)
            for name in names:
                spec = specs[name]
                mic_path, person, mic = inputs(spec, args.out, name)
                camera = args.out / f"{name}-camera.y4m"
                y4m(camera, spec.get("pictures", []), spec["seconds"] + LEAD)
                plan = dict(
                    name=name,
                    out=str(args.out),
                    url=f"http://127.0.0.1:{port}",
                    model=model,
                    microphone=str(mic_path),
                    camera=str(camera),
                    seconds=spec["seconds"] + LEAD,
                    shootAt=LEAD + 8,
                    share="開啟相機" if spec.get("pictures") else None,
                )
                (args.out / f"{name}-plan.json").write_text(
                    json.dumps(plan, ensure_ascii=False)
                )
                subprocess.run(
                    [
                        "node",
                        "browser-real/duplex.mjs",
                        str(args.out / f"{name}-plan.json"),
                    ],
                    cwd=args.frontend,
                    check=False,
                    timeout=900,
                )
                page = json.loads((args.out / f"{name}-page.json").read_text())
                results[name] = judged(page, person, spec, mic, args.out, name)
                print(
                    name,
                    json.dumps(results[name], ensure_ascii=False)[:600],
                    flush=True,
                )
                (args.out / "page.json").write_text(
                    json.dumps(results, ensure_ascii=False, indent=1) + "\n"
                )
        finally:
            preview.terminate()
            preview.wait(timeout=30)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
