"""An agent turn that edits a message below the previous turn's tip: how many tokens does the prefix cache restore?

Each arm serves the same conversation (``--turns`` user turns of ``--per-turn`` tokens), then resends it with one earlier
user message edited (at 25 / 50 / 90 % of the history), and once unchanged. ``cached`` is usage.prompt_tokens_details.cached_tokens.

    python scripts/research/apc_edit_below_tip.py --arm base=/tree --arm cand=/tree --model /path/model --out out.jsonl
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from apc_branch_ab import SYSTEM, cached_of, chat  # noqa: E402
from apc_followup_ttft import launch, shutdown  # noqa: E402
from memory_ab import code_doc  # noqa: E402


def run_arm(name, tree, a, emit):
    proc, url, log = launch(name, tree, a.model, a.port, 0, a.out)
    try:
        chat(url, [{"role": "user", "content": code_doc(999, 600)}], 4)  # warm-up
        users = [
            code_doc(100 + t, a.per_turn) + f"\nQuestion {t}: name one function."
            for t in range(a.turns)
        ]
        # one big first prompt (no earlier turns, so no earlier tips exist), then the edits below its end
        parts = list(users)
        hist = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n".join(parts)},
        ]
        out, usage, secs = chat(url, hist, 16)
        hist.append({"role": "assistant", "content": out or "ok"})
        emit(
            dict(
                arm=name,
                step="cold",
                prompt=usage.get("prompt_tokens"),
                cached=cached_of(usage),
                secs=round(secs, 2),
            )
        )
        tail = {"role": "user", "content": "Next: list two imports."}
        for label, edit in (
            ("repeat", None),
            ("edit90", 0.9),
            ("edit50", 0.5),
            ("edit25", 0.25),
        ):
            msgs = [dict(m) for m in hist]
            if edit is not None:
                k = min(a.turns - 1, int(edit * a.turns))
                edited = list(parts)
                edited[k] = "EDITED " + edited[k]
                msgs[1]["content"] = "\n".join(edited)
            _, usage, secs = chat(url, msgs + [tail], 16)
            p, c = usage.get("prompt_tokens", 0), cached_of(usage)
            emit(
                dict(
                    arm=name,
                    step=label,
                    prompt=p,
                    cached=c,
                    recompute=p - c,
                    secs=round(secs, 2),
                )
            )
    finally:
        shutdown(proc, log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=tree")
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=18996)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--per-turn", type=int, default=3500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "a") as f:

        def emit(row):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps(row), flush=True)

        for spec in a.arm:
            name, tree = spec.split("=", 1)
            run_arm(name, tree, a, emit)


if __name__ == "__main__":
    main()
