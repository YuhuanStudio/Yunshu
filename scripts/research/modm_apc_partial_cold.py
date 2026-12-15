"""MODM QKNorm row: does a partial APC hit equal a cold prefill after earlier traffic on the same engine?

In-process version of ``apc_hit_equals_cold`` (verify executors/identity.py): ``--prior N`` unrelated 128-token requests, then a long
prefix with question A (store), A again, question B (partial hit), clear every tier, B cold. Greedy outputs must be equal.
Exit 0 = equal, 1 = differ, 2 = load failed. usage: modm_apc_partial_cold.py MODEL_DIR [--prior 10] [--layer dense|generic]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def facts(n: int) -> str:
    return "Reference notes. " + " ".join(
        f"Fact {i}: the archive shelf {i} holds ledger volume {i * 7 + 3}."
        for i in range(1, n + 1)
    )


async def run(a) -> int:
    import logging

    logging.basicConfig(level=logging.INFO)
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.mlx_executor import get_mlx_executor
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    settings.set_override("YUNSHU_APC_DISK", False)
    try:
        engine = Engine(a.model, EngineConfig(prefill_step_size=2048))
        await engine.start()
    except Exception as exc:
        print(f"LOAD FAILED {type(exc).__name__}: {exc}", flush=True)
        return 2
    loop = asyncio.get_running_loop()

    async def gen(prompt: str, mx: int) -> list:
        out = []
        async for item in engine.generate_stream(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=mx,
            temperature=0,
            enable_thinking=False,
        ):
            out.extend(item.new_token_ids or [])
        return out

    async def clear() -> None:
        for tier in ("ram", "warm", "ssd"):
            await loop.run_in_executor(get_mlx_executor(), engine.apc_clear, tier)

    if a.identity:  # the ab_identity facts prompts with their follow-up turn (they leave 3040-token decode caches behind)
        from yunshu_verify.executors.identity import notes_text

        follow = "Now answer a different question about the notes above: which ledger volume is on shelf 40?"
        for n in (70, 140, 560):
            first = notes_text(n)
            reply = ""
            out = []
            async for item in engine.generate_stream(
                messages=[{"role": "user", "content": first}],
                max_tokens=128,
                temperature=0,
                enable_thinking=False,
            ):
                out.append(item.new_text or "")
            reply = "".join(out)
            if n != 70:
                async for _ in engine.generate_stream(
                    messages=[
                        {"role": "user", "content": first},
                        {"role": "assistant", "content": reply},
                        {"role": "user", "content": follow},
                    ],
                    max_tokens=128,
                    temperature=0,
                    enable_thinking=False,
                ):
                    pass
    for i in range(a.prior):
        await gen(
            f"[session q prior {i}] Explain in three sentences why topic number {i} matters.",
            128,
        )
    if a.pre_facts:  # the stored entry is a shorter prompt: the hit ends at its (non-grid) length, so the tail prefill starts off the chunk grid
        qb = f"[session q split] {facts(a.facts)}\nQuestion: which ledger volume is on shelf 40?"
        res = []
        for n in a.pre_facts:
            await clear()
            await gen(
                f"[session q split] {facts(n)}\nQuestion: which ledger volume is on shelf 12?",
                8,
            )
            part = await gen(qb, 24)
            await clear()
            cold = await gen(qb, 24)
            res.append((n, part == cold))
            print(f"pre_facts={n}: {'equal' if part == cold else 'DIFFER'}", flush=True)
        bad = [n for n, ok in res if not ok]
        print(
            ("PASS" if not bad else "FAIL")
            + f" partial == cold at pre_facts {a.pre_facts}",
            flush=True,
        )
        return 1 if bad else 0
    prefix = f"[session q split] {facts(a.facts)}\n"
    qa = prefix + "Question: which ledger volume is on shelf 12?"
    qb = prefix + "Question: which ledger volume is on shelf 40?"
    await clear()
    await gen(qa, 24)
    await gen(qa, 24)
    part = await gen(qb, 24)
    await clear()
    cold = await gen(qb, 24)
    same = part == cold
    print(
        ("PASS" if same else "FAIL")
        + f" partial == cold (prior={a.prior}, facts={a.facts})",
        flush=True,
    )
    if not same:
        print("partial:", part[:12], flush=True)
        print("cold:   ", cold[:12], flush=True)
    return 0 if same else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--prior", type=int, default=10)
    ap.add_argument("--facts", type=int, default=240)
    ap.add_argument("--identity", action="store_true")
    ap.add_argument(
        "--pre-facts", type=lambda t: [int(x) for x in t.split(",")], default=[]
    )
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
