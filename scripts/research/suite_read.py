"""Wrong answers of the engine against exact float32 on the 160 tool prompts: the rule, written before any number was seen.

    suite_read.py --out DIR [--tree 1718d0094]     the verdict
    suite_read.py --simulate                       what the design can resolve

TWO KINDS OF FAILURE, never added up:
  no call     a question that needs its tool, and the answer holds no attempt at a call (an answer cut off at the token limit without one counts too)
  wrong call  another tool, a call that is not well-formed or lacks an argument, arguments that do not name what the question named, or any call where
              none was needed
DIFFERENCE: failures of the engine minus failures of exact, per prompt, the engine's cold and restored answers together. The interval is a bootstrap
over QUESTIONS (the short and the long form of one question stay together), 97.5 % because two kinds are judged.
  CLEARLY WORSE  the whole interval lies above 0 and the difference is at least the margin
  NO WORSE       the whole interval lies below the margin
  NOT KNOWN      everything else, "worse by less than the margin" included when the interval still reaches it
MARGIN: 5 points for no call (one more in twenty requests that needed the tool), 3 points for a wrong call (it can do something nobody asked for)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

MARGIN = {"no call": 0.05, "wrong call": 0.03}
LEVEL = 0.975  # with the extension 0.9875


def judge(answer: dict, prompt_id: str, expect: str | None) -> str:
    from tool_prompts import calls_in, fits

    text = answer.get("text") or ""
    calls = [tuple(c) for c in answer.get("calls") or calls_in(text)]
    tried = bool(
        calls or answer.get("raw_calls") or re.search(r"<tool_call>|<function=", text)
    )
    if expect is None:
        return "wrong call" if tried else "right"
    if not tried:
        return "no call"
    good = answer["call"] == expect and calls and calls[0][0] == expect
    return "right" if good and fits(prompt_id, calls[0][1]) else "wrong call"


def rates(rows: list[dict]) -> dict:
    """prompt id -> {kind: share of the answers}."""
    out = {}
    for r in rows:
        got = [judge(a, r["id"], r["expect"]) for a in r["answers"]]
        out[r["id"]] = {k: got.count(k) / len(got) for k in MARGIN}
    return out


def interval(by_question: list[list[float]], rounds: int = 20000, seed: int = 0):
    """Mean of all prompts and its interval, whole questions drawn."""
    sums = np.array([sum(q) for q in by_question])
    sizes = np.array([len(q) for q in by_question])
    pick = np.random.default_rng(seed).integers(0, len(sums), (rounds, len(sums)))
    means = sums[pick].sum(1) / sizes[pick].sum(1)
    low, high = np.quantile(means, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
    return sums.sum() / sizes.sum(), low, high


def verdict(diff: float, low: float, high: float, margin: float) -> str:
    if low > 0 and diff >= margin:
        return "CLEARLY WORSE"
    return "NO WORSE" if high < margin else "NOT KNOWN"


def compare(name: str, base: dict, arms: list[dict]) -> None:
    for kind, margin in MARGIN.items():
        ids = [i for i in base if kind == "wrong call" or "-call-" in i]
        questions: dict = {}
        for i in ids:
            d = np.mean([a[i][kind] for a in arms]) - base[i][kind]
            questions.setdefault(i.split("-", 1)[1], []).append(float(d))
        diff, low, high = interval(list(questions.values()))
        a, b = (
            np.mean([np.mean([x[i][kind] for x in xs]) for i in ids])
            for xs in (arms, [base])
        )
        print(
            f"{name:28} {kind:10} {a:.3f} against exact {b:.3f} over {len(ids)} prompts: {diff * 100:+.1f} points [{low * 100:+.1f}, {high * 100:+.1f}], margin {margin * 100:.0f}: {verdict(diff, low, high, margin)}"
        )


def simulate() -> None:
    """How often each verdict comes out for a true difference. A prompt fails with a chance of its own; the rounding moves that chance prompt by prompt."""
    rng = np.random.default_rng(1)
    print(
        "no call, 40 questions x 2 forms; exact 4 answers, engine 8; share of 400 made-up experiments"
    )
    for base in (0.03, 0.08):
        for spread in (0.05, 0.15):
            for true in (0.0, 0.05, 0.10, 0.15):
                got: list = []
                width = []
                for _ in range(400):
                    p = rng.beta(base * 2, (1 - base) * 2, (40, 1))
                    p = np.clip(np.repeat(p, 2, 1), 0, 1)
                    # the rounding moves each prompt's chance around the shifted one, whose mean it keeps
                    mean = np.clip(p + true, 1e-4, 1 - 1e-4)
                    size = np.maximum(mean * (1 - mean) / spread**2 - 1, 0.05)
                    e = rng.beta(mean * size, (1 - mean) * size)
                    d = rng.binomial(8, e) / 8 - rng.binomial(4, p) / 4
                    m, low, high = interval(d.tolist(), 1000)
                    got.append(verdict(m, low, high, 0.05))
                    width.append((high - low) / 2)
                print(
                    f"exact {base:.2f}, spread {spread:.2f}, true {true * 100:+3.0f} points: worse {got.count('CLEARLY WORSE') / 400:.2f}  no worse {got.count('NO WORSE') / 400:.2f}  not known {got.count('NOT KNOWN') / 400:.2f}  half width {np.mean(width) * 100:.1f} points"
                )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--tree", default="1718d0094")
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--more", action="store_true")
    p.add_argument("--pair", nargs=2, metavar=("BASE", "ARM"))
    a = p.parse_args()
    if a.simulate:
        simulate()
        return 0
    load = lambda n: json.loads((a.out / f"suite-{n}.json").read_text())  # noqa: E731
    if a.pair:  # any two arms of the same prompts, by the same margins at 97.5 %
        base, arm = (load(n) for n in a.pair)
        if [(x["id"], x["tokens"]) for x in base] != [
            (x["id"], x["tokens"]) for x in arm
        ]:
            print("not the same prompts: no verdict")
            return 1
        print(f"base (called 'exact' below): {a.pair[0]}")
        compare(a.pair[1], rates(base), [rates(arm)])
        return 0
    names = ("exact", f"{a.tree}-cold", f"{a.tree}-restored")
    rows = {n: load(n) for n in names}
    if a.more:  # the one extension: everything together, at the stricter level
        global LEVEL
        LEVEL = 0.9875
        for n, extra in zip(
            names,
            ("exact-more", f"{a.tree}-more-cold", f"{a.tree}-more-restored"),
            strict=True,
        ):
            rows[n] += load(extra)
    else:
        rows["stock-bf16"] = load("stock-bf16")
    total = 240 if a.more else 160
    ids = [r["id"] for r in rows["exact"]]
    for n, r in rows.items():
        if [x["id"] for x in r] != ids or len(ids) != total:
            print(f"{n}: not the same {total} prompts: no verdict")
            return 1
        if [x["tokens"] for x in r] != [x["tokens"] for x in rows["exact"]]:
            print(f"{n}: a prompt has another length than in the exact run: no verdict")
            return 1
    cold, restored = rows[f"{a.tree}-cold"], rows[f"{a.tree}-restored"]
    print(
        f"from a checkpoint: cold {sum(r['cached'] > 0 for r in cold)}, restored {sum(r['cached'] > 0 for r in restored)} of {total}"
    )
    if any(r["cached"] for r in cold):
        print("the cold answers were not all cold: no verdict")
        return 1
    got = {n: rates(r) for n, r in rows.items()}
    engine = [got[f"{a.tree}-cold"], got[f"{a.tree}-restored"]]
    compare("VERDICT engine", got["exact"], engine)
    print("for information, not judged:")
    for name, arm in (
        ("engine cold", engine[:1]),
        ("engine restored", engine[1:]),
        *((("stock bf16", [got["stock-bf16"]]),) if "stock-bf16" in got else ()),
    ):
        compare(name, got["exact"], arm)
    for n, r in rows.items():
        seen = {}
        for x in r:
            for y in x["answers"]:
                key = (
                    x["id"].split("-")[0],
                    x["id"].split("-")[2],
                    judge(y, x["id"], x["expect"]),
                )
                seen[key] = seen.get(key, 0) + 1
        limit = sum(y["n"] >= 96 for x in r for y in x["answers"])
        print(
            f"{n}: {dict(sorted(seen.items()))}, {limit} answers reached the token limit"
        )
        for x in r:
            for y in x["answers"]:
                if judge(y, x["id"], x["expect"]) == "wrong call":
                    print(
                        f"   wrong call {x['id']}: {(y.get('calls') or y.get('text') or '')!s:.140}".replace(
                            "\n", " "
                        )
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
