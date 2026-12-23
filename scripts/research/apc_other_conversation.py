"""A second conversation restores the first one's opening from the SSD tier and answers as a cold run does (B-197,
B-411).

  apc_other_conversation.py --model M --out F.json [--ctx 32768]

Server A: conversation A = [system P, question 1], then the server stops.
Server B: a new process on the same SSD directory; conversation B = [system P, question 2] restores P from the SSD
          (the sparse-attention index of the checkpoint is selected from for B's question).
Server C: B cold on an empty directory: the reference.
The verdict compares token by token; a run without a cache hit, or a cold run with one, is an error."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def compare(cold: dict, warm: dict, prefix_tokens: int) -> dict:
    """First differing token, the largest logprob gap over the common tokens, and the cache engagement."""
    if cold["cached"]:
        raise RuntimeError(f"the cold reference hit the cache ({cold['cached']})")
    if (warm["cached"] or 0) < prefix_tokens // 2:
        raise RuntimeError(f"the restore did not engage: cached {warm['cached']}")
    same = 0
    for a, b in zip(cold["toks"], warm["toks"], strict=False):
        if a != b:
            break
        same += 1
    equal = cold["toks"] == warm["toks"]
    gaps = [
        abs(a - b) for a, b in zip(cold["lps"][:same], warm["lps"][:same], strict=True)
    ]
    return {
        "tokens_equal": equal,
        "equal_prefix": same,
        "of": len(cold["toks"]),
        "max_logprob_gap": max(gaps, default=math.inf),
        "cached": warm["cached"],
        "prompt_tokens": warm["pt"],
    }


def main() -> int:
    import apc_restore_identity as identity
    import tfbench as t

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not Path(a.model).is_dir():
        print(f"no model at {a.model}", file=sys.stderr)
        return 2
    system = {"role": "system", "content": t.load_prompt(f"prose-{a.ctx}")}
    first = [system, {"role": "user", "content": "Who is named first in the text?"}]
    second = [
        system,
        {"role": "user", "content": "List the places the text names, in order."},
    ]
    work = Path(a.out).resolve().parent
    res = {}
    env = {"YUNSHU_APC_DISK_DIR": str(work / "apc-shared")}
    s = t.Srv("yunshu", env, "other-A", model=a.model)
    try:
        identity.ask(s.url, s.model, first, 8)
        time.sleep(20)  # the writer thread finishes the checkpoint files
    finally:
        s.kill()
    s = t.Srv("yunshu", env, "other-B", model=a.model)
    try:
        res["warm"] = identity.ask(s.url, s.model, second, a.tokens)
    finally:
        s.kill()
    s = t.Srv(
        "yunshu",
        {"YUNSHU_APC_DISK_DIR": str(work / "apc-cold")},
        "other-C",
        model=a.model,
    )
    try:
        res["cold"] = identity.ask(s.url, s.model, second, a.tokens)
    finally:
        s.kill()
    verdict = compare(res["cold"], res["warm"], a.ctx)
    Path(a.out).write_text(json.dumps({"verdict": verdict, **res}))
    print(json.dumps(verdict))
    return 0 if verdict["tokens_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
