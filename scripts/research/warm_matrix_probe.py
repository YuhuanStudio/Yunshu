"""Warm TTFT matrix: for each context size, (a) exact repeat, (b) follow-up turn (previous reply replayed + new user
turn), (c) shared system prompt + new user turn.  Every request is non-stream max_tokens 1 greedy; per request it
records wall ms, cached_tokens and the server's x_yunshu latency durations (apc_lookup_restore, prefill, first_decode).

Usage: warm_matrix_probe.py --url U --model M --tokenizer DIR --out F.json [--ctx 1024 8192 32768] [--reps 3]"""

from __future__ import annotations

import argparse
import json
import statistics

try:
    from . import conc_probe, prompt_len
    from . import warm_ttft_probe as wp
except ImportError:  # run as a script
    import conc_probe
    import prompt_len
    import warm_ttft_probe as wp

import httpx


def chat(url, model, messages, max_tokens):
    b = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    t0 = wp.time.perf_counter()
    r = httpx.post(url + "/v1/chat/completions", json=b, timeout=900)
    wall = (wp.time.perf_counter() - t0) * 1000
    wp.check(r)
    d = r.json()
    lat = (d.get("x_yunshu") or {}).get("latency") or {}
    det = (d.get("usage") or {}).get("prompt_tokens_details") or {}
    return d["choices"][0]["message"].get("content") or "", {
        "wall_ms": round(wall, 2),
        "prompt_tokens": d["usage"]["prompt_tokens"],
        "cached_tokens": det.get("cached_tokens", 0),
        "durations_ms": lat.get("durations_ms"),
    }


def user_text(tok, n, salt):
    b = conc_probe.body("m", salt, 1, None, True, n, tok)
    return b["messages"][0]["content"]


def med(rows):
    keys = sorted({k for r in rows for k in (r["durations_ms"] or {})})
    out = {
        "wall_ms": statistics.median(r["wall_ms"] for r in rows),
        "cached_tokens": [r["cached_tokens"] for r in rows],
        "prompt_tokens": [r["prompt_tokens"] for r in rows],
    }
    for k in keys:
        v = [
            r["durations_ms"][k]
            for r in rows
            if (r["durations_ms"] or {}).get(k) is not None
        ]
        if v:
            out[k] = statistics.median(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, nargs="+", default=[1024, 8192, 32768])
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    tok = prompt_len.load_tokenizer(a.tokenizer)
    res = {}
    chat(a.url, a.model, [{"role": "user", "content": "hello"}], 2)  # warm the server
    for n in a.ctx:
        cell = {}
        base = 1000 * n + 7
        # (a) exact repeat
        msgs = [{"role": "user", "content": user_text(tok, n, base)}]
        _, cold = chat(a.url, a.model, msgs, 8)
        cell["cold"] = cold
        cell["a_exact"] = [chat(a.url, a.model, msgs, 1)[1] for _ in range(a.reps)]
        # (b) follow-up turn: cold turn 1 with a 48-token reply, then the reply replayed + a new user turn
        rows = []
        for i in range(a.reps):
            m1 = [{"role": "user", "content": user_text(tok, n, base + 10 + i)}]
            reply, _ = chat(a.url, a.model, m1, 48)
            m2 = m1 + [
                {"role": "assistant", "content": reply},
                {
                    "role": "user",
                    "content": f"Now summarize your answer in one sentence ({i}).",
                },
            ]
            rows.append(chat(a.url, a.model, m2, 1)[1])
        cell["b_followup"] = rows
        # (c) shared system prompt (n tokens) + a new short user turn each time
        sysmsg = {"role": "system", "content": user_text(tok, n, base + 99)}
        chat(a.url, a.model, [sysmsg, {"role": "user", "content": "prime"}], 1)
        rows = [
            chat(
                a.url,
                a.model,
                [
                    sysmsg,
                    {"role": "user", "content": f"Question {i}: what is this about?"},
                ],
                1,
            )[1]
            for i in range(a.reps)
        ]
        cell["c_sysprompt"] = rows
        res[str(n)] = cell
        print(
            n,
            json.dumps(
                {k: (med(v) if isinstance(v, list) else v) for k, v in cell.items()}
            ),
            flush=True,
        )
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("complete: true", flush=True)


if __name__ == "__main__":
    main()
