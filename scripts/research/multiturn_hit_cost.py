"""Multi-turn prefix-hit cost of the grid-only checkpoint rule, measured on a tiny Flash-Next checkpoint (tier T1).

A conversation of T turns is sent as T requests to ONE server, so request j+1 hits what request j stored. For each
request: prompt_tokens and cached_tokens come from the response usage. ``new`` is how many tokens the turn added;
``recomputed`` is prompt - cached; ``extra`` = recomputed - new is the work a hit repeats because the checkpoint it
restored from sat earlier than the end of the previous prompt (grid-only: the last atom boundary, 512-2048 tokens
earlier). Compare the same run on two trees (base and cand) with ``compare``.

Two assistant-turn modes: synthetic (default; a deterministic assistant text, so tokens are canonical and every hit is
a prompt-end hit) and --replay-reply (the assistant turn is the text the server returned, which also exercises the
reply-end decode-tail hit when the text re-tokenizes to the generated ids; ``cached`` then shows whether it did).

Run under gpuq: python multiturn_hit_cost.py run --model <tiny ckpt> --work <dir> --port 18993 --out <json>
CPU:            python multiturn_hit_cost.py compare base.json cand.json [--ms-per-token 0.56]
"""

import argparse
import json
import os
import signal
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ASSISTANT_WORDS = 300


def filler(tag: str, words: int) -> str:
    """Deterministic text of ``words`` distinct-ish words (no repeats across tags)."""
    return " ".join(f"{tag}w{i}" for i in range(words))


def conversation(turns: int, user_words: int) -> list[tuple[str, str]]:
    """The user and (synthetic) assistant text of every turn."""
    return [
        (filler(f"u{t}", user_words), filler(f"a{t}", ASSISTANT_WORDS))
        for t in range(turns)
    ]


def messages_for(
    conv: list[tuple[str, str]], upto: int, replies: list[str] | None = None
) -> list[dict]:
    """The request of turn ``upto`` (1-based): every earlier user + assistant pair, then this turn's user message.
    ``replies`` (replay mode) replaces the synthetic assistant text with what the server returned."""
    out: list[dict] = []
    for t in range(upto):
        user, assistant = conv[t]
        out.append({"role": "user", "content": user})
        if t < upto - 1:
            out.append(
                {
                    "role": "assistant",
                    "content": replies[t] if replies is not None else assistant,
                }
            )
    return out


def rows(usages: list[dict]) -> list[dict]:
    """Per request: prompt, cached, new (tokens the turn added), recomputed and extra (see the module doc)."""
    out = []
    previous = 0
    for j, u in enumerate(usages):
        prompt, cached = int(u["prompt_tokens"]), int(u["cached_tokens"])
        new = prompt - previous
        recomputed = prompt - cached
        out.append(
            {
                "turn": j + 1,
                "prompt": prompt,
                "cached": cached,
                "new": new,
                "recomputed": recomputed,
                "extra": recomputed - new,
            }
        )
        previous = prompt
    return out


def compare(base: list[dict], cand: list[dict], ms_per_token: float) -> list[dict]:
    """Per turn after the first: the extra recomputed tokens cand repeats over base, and that as milliseconds."""
    out = []
    for b, c in zip(base, cand, strict=True):
        if b["turn"] == 1:
            continue
        extra = c["recomputed"] - b["recomputed"]
        out.append(
            {
                "turn": b["turn"],
                "prompt": c["prompt"],
                "base_cached": b["cached"],
                "cand_cached": c["cached"],
                "extra_tokens": extra,
                "extra_ms": round(extra * ms_per_token, 1),
            }
        )
    return out


def ask(port: int, msgs: list[dict], max_tokens: int) -> dict:
    body = json.dumps(
        {"model": "m", "messages": msgs, "max_tokens": max_tokens, "temperature": 0}
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        body,
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def run(
    model: str,
    work: str,
    port: int,
    turns: int,
    user_words: int,
    replay: bool,
    reply_tokens: int,
) -> list[dict]:
    import apc_restart_probe as probe

    os.makedirs(work, exist_ok=True)
    home = os.path.join(work, "home")
    os.makedirs(home, exist_ok=True)
    conv = conversation(turns, user_words)
    p = probe.serve(model, port, home, os.path.join(work, "server.log"))
    usages: list[dict] = []
    replies: list[str] = []
    try:
        for j in range(1, turns + 1):
            resp = ask(
                port,
                messages_for(conv, j, replies if replay else None),
                reply_tokens if replay else 1,
            )
            usages.append(
                {
                    "prompt_tokens": resp["usage"]["prompt_tokens"],
                    "cached_tokens": probe.cached_of(resp),
                }
            )
            replies.append(resp["choices"][0]["message"].get("content") or "")
            print(f"[turn {j}] {usages[-1]}", flush=True)
    finally:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(60)
    return rows(usages)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--port", type=int, default=18993)
    r.add_argument("--out", required=True)
    r.add_argument("--turns", type=int, default=6)
    r.add_argument("--user-words", type=int, default=700)
    r.add_argument("--replay-reply", action="store_true")
    r.add_argument("--reply-tokens", type=int, default=200)
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("cand")
    c.add_argument(
        "--ms-per-token", type=float, default=0.56
    )  # Flash-Next cold prefill, measured at 12K ids
    a = ap.parse_args()
    if a.cmd == "run":
        result = run(
            a.model,
            a.work,
            a.port,
            a.turns,
            a.user_words,
            a.replay_reply,
            a.reply_tokens,
        )
        Path(a.out).write_text(json.dumps(result, indent=1))
        bad = [x for x in result[1:] if x["cached"] == 0]
        if bad:
            print("FAIL: a follow-up turn hit nothing", bad)
            return 1
        return 0
    base = json.loads(Path(a.base).read_text())
    cand = json.loads(Path(a.cand).read_text())
    for line in compare(base, cand, a.ms_per_token):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
