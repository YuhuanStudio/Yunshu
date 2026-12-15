"""Real-model sanity check of the per-request typical-p / DRY / mirostat samplers (MS-030).

Usage: python scripts/research/sampler_extras_check.py MODEL_DIR [--out FILE]

Prints one JSON line per case: {"case", "ok", "text", "finish", "tokens"}. Run it on main and on the branch and diff the
`defaults` / `explicit_off` / `greedy` texts (they must be byte-identical); each sampler case must be non-empty valid
text. Exit 1 when a case fails. Small models only (the M3 lane).
"""

import asyncio
import json
import sys

PROMPT = "Write two sentences about a lighthouse keeper. Repeat yourself as little as possible."

CASES = {
    "greedy": dict(temperature=0.0),
    "defaults": dict(temperature=0.8, seed=7),
    "explicit_off": dict(
        temperature=0.8, seed=7, typical_p=1.0, mirostat=0, dry_multiplier=0.0
    ),
    "typical_p": dict(temperature=0.8, seed=7, typical_p=0.9),
    "mirostat2": dict(
        temperature=0.8, seed=7, mirostat=2, mirostat_tau=5.0, mirostat_eta=0.1
    ),
    "dry": dict(
        temperature=0.8, seed=7, dry_multiplier=0.8, dry_base=1.75, dry_allowed_length=2
    ),
    "all": dict(temperature=0.8, seed=7, typical_p=0.9, dry_multiplier=0.8),
}


async def main(model: str, out: str | None) -> int:
    from yunshu_engine.engine import Engine

    engine = Engine(model)
    await engine.start()
    bad = 0
    lines = []
    for name, kw in CASES.items():
        try:
            r = await engine.generate(
                messages=[{"role": "user", "content": PROMPT}],
                max_tokens=64,
                enable_thinking=False,
                **kw,
            )
            text = r["text"]
            ok = bool(text.strip()) and "�" not in text and r["completion_tokens"] > 0
            rec = dict(
                case=name,
                ok=ok,
                text=text,
                finish=r["finish_reason"],
                tokens=r["completion_tokens"],
            )
        except Exception as e:  # a failing case is a result, not a crash
            ok = False
            rec = dict(
                case=name,
                ok=False,
                text=f"{type(e).__name__}: {e}",
                finish=None,
                tokens=0,
            )
        bad += not ok
        lines.append(json.dumps(rec))
        print(lines[-1], flush=True)
    if out:
        with open(out, "w") as f:
            f.write("\n".join(lines) + "\n")
    await engine.stop()
    return 1 if bad else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args[args.index("--out") + 1] if "--out" in args else None
    sys.exit(asyncio.run(main(args[0], out)))
