"""Within-version identity: every prompt run solo must equal the same prompt inside a burst (greedy, one build).

Usage: solo_burst_identity.py --url U --model M --tokenizer DIR --out F.json [--ctx 48,1500] [--rows 8] [--tokens 48]
Exits nonzero on any mismatch or incomplete stream (fails closed)."""

from __future__ import annotations

import argparse
import json
import random
import threading
import time

try:
    from . import conc_probe, prompt_len
except ImportError:  # run as a script
    import conc_probe
    import prompt_len


def compare(solo: dict[str, str], bursts: list[dict[str, str]]) -> list[str]:
    """Mismatch lines: a prompt whose burst digest differs from its solo digest, or a prompt missing from a burst."""
    bad = []
    for bi, burst in enumerate(bursts):
        for name, sha in solo.items():
            got = burst.get(name)
            if got is None:
                bad.append(f"burst{bi} {name}: missing")
            elif got != sha:
                bad.append(f"burst{bi} {name}: {got} != solo {sha}")
    return bad


def run_group(
    url, bodies: dict[str, dict], delays: dict[str, float], ctx: int
) -> dict[str, dict]:
    rows: list = []
    lock = threading.Lock()
    t0 = time.perf_counter()
    errors: list = []

    def go(name):
        try:
            time.sleep(delays.get(name, 0.0))
            conc_probe.run_one(url, bodies[name], name, t0, rows, lock, ctx)
        except Exception as e:  # noqa: BLE001 - recorded, then fails closed
            errors.append(f"{name}: {e!r}")

    ths = [threading.Thread(target=go, args=(n,)) for n in bodies]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if errors or len(rows) != len(bodies):
        raise SystemExit(f"incomplete group: {errors}")
    return {r["name"]: r for r in rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", default="48,1500")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument(
        "--hit-check",
        action="store_true",
        help="also run each prompt solo a second time (an APC hit) and compare it with the cold solo run",
    )
    a = ap.parse_args()
    tok = prompt_len.load_tokenizer(a.tokenizer)
    report: dict = {"cells": []}
    bad_all: list[str] = []
    for ctx in [int(x) for x in a.ctx.split(",")]:
        bodies = {
            f"P{i}": conc_probe.body(a.model, 200 + i, a.tokens, None, True, ctx, tok)
            for i in range(a.rows)
        }
        warm = run_group(a.url, {"w": bodies["P0"]}, {}, ctx)
        solo = {
            n: run_group(a.url, {n: b}, {}, ctx)[n]["text_sha"]
            for n, b in bodies.items()
        }
        rehit = (
            {
                n: run_group(a.url, {n: b}, {}, ctx)[n]["text_sha"]
                for n, b in bodies.items()
            }
            if a.hit_check
            else {}
        )
        rnd = random.Random(7)
        bursts = [
            {n: r["text_sha"] for n, r in run_group(a.url, bodies, {}, ctx).items()},
            {
                n: r["text_sha"]
                for n, r in run_group(
                    a.url, bodies, {n: rnd.uniform(0, 0.4) for n in bodies}, ctx
                ).items()
            },
        ]
        bad = compare(solo, bursts)
        if rehit:
            bad += [f"rehit {b}" for b in compare(solo, [rehit])]
        bad_all += [f"ctx{ctx} {b}" for b in bad]
        report["cells"].append(
            {
                "ctx": ctx,
                "solo": solo,
                "bursts": bursts,
                "bad": bad,
                "rehit": rehit,
                "warm": warm["w"]["text_sha"],
            }
        )
        print(
            f"ctx {ctx}: {'IDENTICAL' if not bad else 'MISMATCH ' + str(len(bad))}",
            flush=True,
        )
    report["bad"] = bad_all
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1)
    if bad_all:
        print("\n".join(bad_all), flush=True)
        raise SystemExit(1)
    print("complete: true", flush=True)


if __name__ == "__main__":
    main()
