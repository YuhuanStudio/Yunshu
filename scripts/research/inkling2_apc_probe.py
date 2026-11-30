"""Prefix-cache reuse on Inkling-2-Mini through a real server: why does a repeated ~1K prompt report cached_tokens 0?

    inkling2_apc_probe.py --model DIR --out F          (gpuq only)

For prompts of about 700, 1200, 3000 and 9000 tokens: the same request twice, then the request extended by one turn. Prints each
request's prompt_tokens and cached_tokens, and the server-log lines that mention the prefix cache (stores, refusals, misses)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

SENTENCE = "The quick brown fox jumps over the lazy dog near the quiet river bank. "


def ask(c, messages, **kw):
    r = c.oa.chat.completions.create(
        model=c.model, messages=messages, max_tokens=8, temperature=0, **kw
    )
    d = getattr(r.usage, "prompt_tokens_details", None)
    return r.usage.prompt_tokens, getattr(d, "cached_tokens", None) if d else None


def main() -> int:
    from m3sweep_jobs import routes_make_ctx, start_server, write

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    srv = start_server(a.model, "inkling-apc", ["YUNSHU_APC_DISK=0"], timeout=900)
    rows = []
    try:
        c = routes_make_ctx(srv, "", "vlm")
        for n in (60, 100, 250, 700):  # sentences, about 14 tokens each
            doc = SENTENCE * n
            base = [{"role": "user", "content": f"{doc}\nSay OK."}]
            follow = [
                *base,
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": "Say OK again."},
            ]
            row = {"sentences": n}
            row["first"], row["repeat"], row["follow_up"] = (
                ask(c, base),
                ask(c, base),
                ask(c, follow),
            )
            row["follow_up_again"] = ask(c, follow)
            rows.append(row)
            print("ROW", json.dumps(row), flush=True)
    finally:
        log = srv.log_tail(4000)
        srv.kill()
    apc = [
        ln
        for ln in log.splitlines()
        if re.search(r"apc|prefix|checkpoint|cache", ln, re.I)
    ][-60:]
    for ln in apc:
        print("LOG", ln[:300], flush=True)
    write(a.out, {"kind": "inkling2_apc", "rows": rows, "log": apc, "complete": True})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
