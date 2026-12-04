"""A long conversation of N turns on one server: the first is cold, every later one should hit the checkpoint the turn before left (run under gpuq).

    conversation_turns.py --model DIR --work DIR --ctx 1032505 --turns 4 [--out F.json]

Turn 1 is one cold prompt of --ctx served tokens (max_tokens 16). Turn k >= 2 sends the whole conversation back (the reply as the assistant message, then a short new question), streamed.
After every turn the line printed at once carries its usage (cached_tokens), TTFT, the host swap, Metal active and peak, and the APC entries (tokens, bytes, tier): a turn that
re-prefills shows cached_tokens 0. gpuq's own line reports the job's swap. Exits 1 when any turn after the first cached nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from warm_turn_long import GIB, cache, chat, get  # noqa: E402


def mem(m: dict) -> dict:
    return {
        "metal_active_gib": round(m["mlx"]["active_bytes"] / GIB, 2),
        "metal_peak_gib": round(m["mlx"]["peak_bytes"] / GIB, 2),
        "swap_used_gib": m["host"].get("swap_used_gb"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18998)
    ap.add_argument("--ctx", type=int, default=1032505)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import apc_restart_probe as probe
    import prompt_len

    os.environ.update(YUNSHU_DEBUG_ROUTES="1", YUNSHU_AUTH_DISABLED="1")
    tok = prompt_len.load_tokenizer(a.model)
    prompt = probe.make_prompt(tok, a.ctx - 8)
    home = os.path.join(a.work, "home")
    os.makedirs(home, exist_ok=True)
    p = probe.serve(a.model, a.port, home, os.path.join(a.work, "s.log"))
    res: dict = {"ctx": a.ctx, "turns": [], "complete": False}
    try:
        with probe.heartbeat("conversation"):
            messages = [{"role": "user", "content": prompt}]
            for k in range(1, a.turns + 1):
                t = chat(a.port, messages, 16, stream=k > 1)
                rows = cache(a.port)
                m = mem(get(a.port, "/v1/yunshu/memory"))
                line = {
                    "turn": k,
                    "prompt_tokens": t["usage"].get("prompt_tokens"),
                    "cached_tokens": (
                        t["usage"].get("prompt_tokens_details") or {}
                    ).get("cached_tokens"),
                    "ttft_s": round(t["ttft_s"], 2) if t.get("ttft_s") else None,
                    "wall_s": round(t["wall_s"], 1),
                    "memory": m,
                    "entries": [
                        {
                            "tokens": e.get("tokens"),
                            "gib": round((e.get("bytes_logical") or 0) / GIB, 2),
                            "tier": e.get("tier"),
                        }
                        for e in rows
                    ],
                }
                res["turns"].append(line)
                print("turn", json.dumps(line), flush=True)
                messages = messages + [
                    {"role": "assistant", "content": t["text"]},
                    {"role": "user", "content": f"Answer in one word, round {k + 1}."},
                ]
        res["complete"] = all((x["cached_tokens"] or 0) > 0 for x in res["turns"][1:])
    finally:
        os.killpg(p.pid, signal.SIGKILL)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0 if res["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
