"""Does the assistant-turn-start checkpoint cut change outputs? One engine, greedy, cut on or off.

Run through gpuq: textapc_cut_ab.py MODEL_DIR --out OUT.json --cut on|off [--text-mode]
The cut is switched off by making ``assistant_turn_starts`` find nothing (the only source of the new cut points).
Cells: long single-turn prompts (cold), and a 3-turn follow-up chain (each turn re-renders the history).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def conversations() -> list[tuple[str, list[dict]]]:
    para = "The quick brown fox jumps over the lazy dog near the river bank. "
    single = [{"role": "user", "content": "Summarize in one line: " + para * 14}]
    chain = [
        {"role": "user", "content": "Tell me about foxes and rivers. " + para * 10}
    ]
    return [("single", single), ("chain", chain)]


async def main(a) -> int:
    from yunshu_engine import apc_manager as am
    from yunshu_engine import prompt_ids
    from yunshu_engine.engine import Engine as VLMEngine

    if a.cut == "off":
        prompt_ids.assistant_turn_starts = lambda arr, header: []
        am.assistant_turn_starts = prompt_ids.assistant_turn_starts
    eng = VLMEngine(a.model, text_mode=a.text_mode)
    await eng.start()
    be = eng._apc_backend
    res = {
        "cut": a.cut,
        "alignment": be.prefill_alignment if be else None,
        "stride": eng._apc_prefill_stride,
        "cells": [],
    }
    for name, msgs in conversations():
        for turn in range(3 if name == "chain" else 1):
            out = await eng.generate(
                messages=msgs,
                max_tokens=40,
                temperature=0.0,
                enable_thinking=False,
                logprobs=True,
            )
            text = out.get("text") or out.get("content") or ""
            lp = out.get("logprobs")
            res["cells"].append(
                {
                    "cell": f"{name}{turn}",
                    "text": text,
                    "cached": out.get("cached_tokens"),
                    "prompt_tokens": out.get("prompt_tokens"),
                    "logprobs": json.loads(json.dumps(lp, default=str)) if lp else None,
                }
            )
            print(
                name,
                turn,
                out.get("cached_tokens"),
                out.get("prompt_tokens"),
                repr(text[:60]),
                flush=True,
            )
            msgs = [
                *msgs,
                {"role": "assistant", "content": text},
                {"role": "user", "content": "And then? Continue briefly."},
            ]
    Path(a.out).write_text(json.dumps(res, indent=1))
    await eng.stop()
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--out", required=True)
    p.add_argument("--cut", choices=["on", "off"], required=True)
    p.add_argument("--text-mode", action="store_true")
    raise SystemExit(asyncio.run(main(p.parse_args())))
