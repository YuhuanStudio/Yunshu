"""Soak of the Realtime voice path (SPEC-60 stage 5) on one throwaway server: ATD turn detection, a chat model that
hears, Drama-3, and another model decoding beside them for the whole run.

Sessions of ten spoken turns at speaking pace follow each other, semantic_vad and server_vad in turn, until
``--minutes`` are over. Reported: first audio after the end of speech (p50, p95), dropped sessions, requests that
failed beside them, and the server's physical footprint over time (peak, and how much it grew after warm-up).

The server is always killed. No turn at all, or a failed first session, ends the run at once.
"""

import argparse
import json
import math
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GIB = 1024**3


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def memory_summary(samples: list[tuple[float, float]], warmup_s: float) -> dict:
    """``(seconds, GiB)`` samples: the peak, and the growth from the first minute after warm-up to the last."""
    if not samples:
        return {}
    end = samples[-1][0]
    first = [g for t, g in samples if warmup_s <= t < warmup_s + 60]
    last = [g for t, g in samples if t > end - 60]
    out = {"peak_gib": round(max(g for _, g in samples), 2), "samples": len(samples)}
    if first and last and end - warmup_s >= 120:
        a, b = statistics.median(first), statistics.median(last)
        out |= {
            "after_warmup_gib": round(a, 2),
            "at_end_gib": round(b, 2),
            "growth_gib": round(b - a, 2),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drama", type=Path, required=True)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--chat", type=Path, required=True, help="hears audio")
    parser.add_argument("--beside", type=Path, required=True, help="decodes beside")
    parser.add_argument("--atd", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--out", type=Path, required=True, help="directory")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    args = parser.parse_args()

    import httpx
    from covaudit_session import Srv
    from fish_live_check import TURNS, realtime_turns, trim_silence
    from process_memory import process_tree_memory
    from realtime_audio_modes import as_bytes, pcm24

    args.out.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="soak-", dir=args.scratch))
    mdir = home / "models"
    mdir.mkdir()
    # the chat model may also be the one decoding beside: each model is linked and loaded once
    models = list(dict.fromkeys((args.drama, args.asr, args.chat, args.beside)))
    for m in models:
        (mdir / m.name).symlink_to(m.resolve())
    token = "soak-token"
    srv = Srv(
        str(args.chat),
        args.src,
        home,
        home / "server.log",
        [
            f"YUNSHU_AUTH_TOKEN={token}",
            f"YUNSHU_REALTIME_TURN_MODEL={args.atd}",
            "YUNSHU_REALTIME_AUDIO_INPUT=direct",
            "YUNSHU_CACHE_RESERVE_PCT=1",
        ],
        models_dir=str(mdir),
        token=token,
    )
    result: dict = {"turns": [], "dropped_sessions": [], "beside": {"ok": 0}}
    errors: list[str] = []
    samples: list[tuple[float, float]] = []
    stop = threading.Event()
    headers = {"Authorization": f"Bearer {token}"}
    try:
        srv.wait_ready()
        with httpx.Client(headers=headers, timeout=900) as client:
            for m in models:
                r = client.post(f"{srv.url}/v1/models/load", json={"model": m.name})
                if r.status_code != 200:
                    raise RuntimeError(f"load {m.name}: {r.status_code} {r.text[:300]}")
            clips = []
            for i, text in enumerate(TURNS):
                body = {"model": args.drama.name, "input": text, "seed": 11 + i}
                r = client.post(
                    f"{srv.url}/v1/audio/speech",
                    json={**body, "response_format": "wav"},
                )
                r.raise_for_status()
                clips.append(as_bytes(trim_silence(pcm24(r.content))))

        start = time.monotonic()

        def watch():
            while not stop.wait(5):
                used = process_tree_memory(srv.proc.pid)["physical_footprint_sum_bytes"]
                samples.append((time.monotonic() - start, used / GIB))

        def beside():
            with httpx.Client(headers=headers, timeout=600) as client:
                n = 0
                while not stop.is_set():
                    n += 1
                    body = {
                        "model": args.beside.name,
                        "max_tokens": 200,
                        "messages": [
                            {"role": "user", "content": f"Explain the number {n}."}
                        ],
                    }
                    try:
                        client.post(
                            f"{srv.url}/v1/chat/completions", json=body
                        ).raise_for_status()
                        result["beside"]["ok"] += 1
                    except Exception as e:  # noqa: BLE001 - counted, the soak goes on
                        errors.append(f"beside {n}: {e}"[:200])
                        time.sleep(1)

        threads = [threading.Thread(target=f, daemon=True) for f in (watch, beside)]
        for t in threads:
            t.start()
        session_no = 0
        while time.monotonic() - start < args.minutes * 60:
            kind = ("semantic_vad", "server_vad")[session_no % 2]
            session = {
                "type": "realtime",
                "output_modalities": ["audio"],
                "instructions": "Answer in one short sentence, in the language of the question.",
                "max_output_tokens": 1024,
                "audio": {"input": {"turn_detection": {"type": kind}}},
            }
            rows: list[dict] = []
            try:
                realtime_turns(srv.url, token, args.chat.name, session, clips, rows)
            except Exception as e:  # noqa: BLE001 - a drop is a result
                result["dropped_sessions"].append(
                    {"session": session_no, "kind": kind, "error": str(e)[:300]}
                )
                print(f"DROP session {session_no} {kind}: {e}"[:400], flush=True)
                if not rows and session_no == 0:
                    raise
            result["turns"] += [{**r, "kind": kind} for r in rows]
            session_no += 1
    finally:
        stop.set()
        time.sleep(0.5)
        srv.kill()
        totals = {
            k: [r["total"] for r in result["turns"] if r["kind"] == k]
            for k in ("semantic_vad", "server_vad")
        }
        result["summary"] = {
            "turns": len(result["turns"]),
            "first_audio_ms": {
                k: {"p50": percentile(v, 0.5), "p95": percentile(v, 0.95), "n": len(v)}
                for k, v in totals.items()
            },
            "dropped_sessions": len(result["dropped_sessions"]),
            "beside_ok": result["beside"]["ok"],
            "beside_errors": len(errors),
            "memory": memory_summary(samples, warmup_s=60),
        }
        result["errors"], result["samples"] = errors[:20], samples
        (args.out / "server.log").write_bytes(
            (home / "server.log").read_bytes()[-300_000:]
        )
        (args.out / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1)
        )
        print(json.dumps(result["summary"]), flush=True)
    if not result["turns"]:
        raise SystemExit("no turn completed")


if __name__ == "__main__":
    main()
