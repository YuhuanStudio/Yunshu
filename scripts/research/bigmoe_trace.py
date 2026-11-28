"""Record prefill and decode expert routing of a big MoE checkpoint on real agentic / code / prose transcripts.

  bigmoe_trace.py MODEL OUT.npz [--corpus DIR] [--window 4096] [--decode 128] [--fraction 0.5] [--agent 20 --code 12 --prose 8]

Sessions are token windows cut from the KLD corpus transcripts (real opencode / Claude Code style sessions, source
files, prose). Each session prefills its window and decodes greedily; the arenas' ``recorder`` hook receives the
host-side expert ids of every layer call (streamed == resident bit for bit, the routing is the router's). The npz
holds ``p/<sid>/<layer>`` (prefill rows) and ``d/<sid>/<layer>`` (decode steps), int16 [rows, top_k], and ``meta``.
Replay offline: scripts/research/bigmoe_replay.py. GPU: submit through gpuq.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

REC: dict[str, dict[int, list[np.ndarray]]] = {}
CUR: list[str | None] = [None]


def heartbeat() -> None:
    """gpuq kills a job that prints nothing for 10 minutes; a slow load must still look alive."""
    import threading

    def beat():
        while True:
            time.sleep(60)
            print("heartbeat", flush=True)

    threading.Thread(target=beat, daemon=True).start()


def record(layer: int, host: np.ndarray) -> None:
    if CUR[0] is not None:
        REC.setdefault(CUR[0], {}).setdefault(layer, []).append(
            host.astype(np.int16)
        )


def windows(corpus: Path, kind: str, count: int, tok, size: int):
    out = []
    for path in sorted(corpus.glob(f"{kind}-*.txt")):
        ids = tok.encode(path.read_text())
        for i in range(0, max(len(ids) - size // 2, 1), size):
            out.append((f"{path.stem}@{i}", tok.decode(ids[i : i + size])))
    return out[:count]


async def run(a) -> tuple[list, dict, list]:
    """Load through the engine (its loader honours per-module quantization / fused-projection checkpoints that a
    bare mlx_vlm.load cannot read, e.g. GLM-5.3 oQ2e), then replay every session through ``Engine.generate``."""
    import os

    os.environ["YUNSHU_ESTREAM_RESIDENT"] = str(a.fraction)
    os.environ["YUNSHU_DRAFT"] = "off"
    os.environ["YUNSHU_GENERIC_HEAD"] = "off"
    from yunshu_engine.engine import Engine

    eng = Engine(a.model)
    await eng.start()
    try:
        arenas = getattr(eng, "_estream_arenas", None)
        if not arenas:
            raise SystemExit("the engine did not stream experts (no arenas)")
        for arena in arenas:
            arena.recorder = record
        layers = [arena.layer for arena in arenas]
        tok = eng._tokenizer
        corpus = Path(a.corpus)
        sessions = []
        for kind, n in (("agent", a.agent), ("code", a.code), ("prose", a.prose)):
            sessions += [
                (kind, sid, text)
                for sid, text in windows(corpus, kind, n, tok, a.window)
            ]
        meta_s = {}
        for kind, sid, text in sessions:
            prompt = (
                "Here is a fragment of a working session:\n\n" + text +
                "\n\nContinue the work: write the next step."
            )
            key = f"{kind}/{sid}".replace("/", "_")
            CUR[0] = key
            t0 = time.time()
            out = await eng.generate(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=a.decode,
                temperature=0.0,
            )
            CUR[0] = None
            meta_s[key] = dict(
                kind=kind,
                tokens=out.get("completion_tokens"),
                total_s=time.time() - t0,
            )
            print(key, meta_s[key], flush=True)
        num_experts = {str(x.layer): x.num_experts for x in arenas}
        return layers, meta_s, num_experts
    finally:
        CUR[0] = None
        await eng.stop()


def main() -> int:
    import asyncio

    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--corpus", default=str(host.BUILD_ROOT / "kld-corpus/v1"))
    ap.add_argument("--window", type=int, default=4096)
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--fraction", type=float, default=0.5)
    ap.add_argument("--agent", type=int, default=20)
    ap.add_argument("--code", type=int, default=12)
    ap.add_argument("--prose", type=int, default=8)
    a = ap.parse_args()
    out = a.out if a.out.endswith(".npz") else a.out + ".npz"
    heartbeat()
    layers, meta_s, num_experts = asyncio.run(run(a))

    arrays, top_k = {}, {}
    for key in meta_s:
        for layer in layers:
            rows = REC.get(key, {}).get(layer, [])
            if not rows:
                continue
            pre = [r for r in rows if r.shape[0] > 1]
            dec = [r[0] for r in rows if r.shape[0] == 1]
            top_k[layer] = int(rows[0].shape[1])
            if pre:
                arrays[f"p/{key}/{layer}"] = np.concatenate(pre)
            if dec:
                arrays[f"d/{key}/{layer}"] = np.stack(dec)
    if not arrays:
        print("no routing was recorded", file=sys.stderr)
        return 1
    meta = dict(
        model=a.model,
        sessions=meta_s,
        layers=layers,
        num_experts=num_experts,
        top_k={str(k): v for k, v in top_k.items()},
        window=a.window,
        decode=a.decode,
        fraction=a.fraction,
    )
    np.savez(out, meta=np.array(json.dumps(meta)), **arrays)
    print(f"complete: wrote {out}: {len(arrays)} traces", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
