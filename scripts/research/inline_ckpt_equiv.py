"""The interior (in-span) prompt checkpoint against the cut-path checkpoint, slot by slot (GPU; one gpuq job).

    capture: python inline_ckpt_equiv.py capture --model DIR --out X.npz [--no-inline] [--target 1493]
    compare: python inline_ckpt_equiv.py compare A.npz B.npz [--json OUT]

``capture`` serves one cold prompt of ``--target`` tokens through the in-process Engine and saves every cache leaf of the
checkpoint the prefix cache is handed at the prompt's last 64-aligned position. ``--no-inline`` forces the cut path on a
tree that has the interior capture. ``compare`` prints the maximum absolute difference per slot type (GDN conv window,
GDN recurrent state, causal windows, K/V). ``group_diffs`` is pure (CPU unit test).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

SLOT_NAMES = {
    "0": "gdn_conv_window",
    "1": "gdn_recurrent_state",
    "2": "window_2",
    "3": "window_3",
}


def slot_type(name: str) -> str:
    """The slot class of a leaf name from ``apc_restore_bits.leaves`` (``<idx>:<Class>.<attr>[j]``)."""
    m = re.search(r":ArraysCache\.cache\[(\d+)\]$", name)
    if m:
        return SLOT_NAMES.get(m.group(1), f"arrays_slot_{m.group(1)}")
    if name.endswith(".keys"):
        return "kv_keys"
    if name.endswith(".values"):
        return "kv_values"
    if name.endswith(".offset"):
        return "offset"
    return name.split(":", 1)[-1]


def group_diffs(a: dict, b: dict) -> dict:
    """``{slot type: {"n": leaves, "max_abs": float, "max_abs_ref": float, "shape_mismatch": [...]}}`` of two leaf dicts
    (name -> numpy array); a name in only one dict is a shape mismatch of its type."""
    import numpy as np

    out: dict = {}
    for name in sorted(set(a) | set(b)):
        g = out.setdefault(
            slot_type(name),
            {"n": 0, "max_abs": 0.0, "max_abs_ref": 0.0, "shape_mismatch": []},
        )
        g["n"] += 1
        if name not in a or name not in b or a[name].shape != b[name].shape:
            g["shape_mismatch"].append(name)
            continue
        x = a[name].astype(np.float64)
        y = b[name].astype(np.float64)
        if x.size:
            g["max_abs"] = max(g["max_abs"], float(np.abs(x - y).max()))
            g["max_abs_ref"] = max(g["max_abs_ref"], float(np.abs(y).max()))
    return out


def build_messages(words: int):
    import omlx_gap_bench as bench

    return bench.doc_messages("equivA", words)


async def capture(a: argparse.Namespace) -> int:
    import mlx.core as mx
    from apc_restore_bits import leaves

    from yunshu_engine.engine import Engine

    got: dict = {}
    n_prompt = {"n": None}
    from yunshu_engine import apc_manager

    cls = apc_manager._Coordinator
    original = cls.store_checkpoint

    def spy(self, token_ids, prompt_cache, **kw):
        n = len(token_ids)
        if n not in got and n % 64 == 0 and n < (n_prompt["n"] or 1 << 30):
            flat = [
                (nm, x)
                for i, c in enumerate(prompt_cache)
                for nm, x in leaves(c, str(i))
            ]
            mx.eval([x for _, x in flat])
            got[n] = {
                nm: __import__("numpy").array(x.astype(mx.float32)) for nm, x in flat
            }
        return original(self, token_ids, prompt_cache, **kw)

    cls.store_checkpoint = spy
    if a.no_inline:
        from yunshu_engine.round_driver.driver import RoundDriver

        plan = RoundDriver._plan_inline

        def no_inline(self, row):
            plan(self, row)
            row.inline_at = 0

        RoundDriver._plan_inline = no_inline
    eng = Engine(a.model)
    await eng.start()
    try:
        tok = eng._tokenizer
        words = a.words
        best = None
        for _ in range(40):
            msgs = build_messages(words)
            ids = tok.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False
            )
            n = len(ids)
            best = (words, n)
            if n == a.target:
                break
            words += 1 if n < a.target else -1
        n_prompt["n"] = best[1]
        res = await eng.generate(
            messages=build_messages(best[0]),
            max_tokens=4,
            temperature=0.0,
            chat_template_kwargs={"enable_thinking": False},
        )
        n_prompt["n"] = int(res.get("prompt_tokens") or best[1])
    finally:
        await eng.stop()
    ckpt = (n_prompt["n"] - 1) // 64 * 64
    if ckpt not in got:
        print(f"FAIL: no store at {ckpt}; stores seen {sorted(got)}", flush=True)
        return 1
    import numpy as np

    np.savez(a.out, **got[ckpt])
    Path(a.out + ".json").write_text(
        json.dumps(
            {
                "prompt_tokens": n_prompt["n"],
                "checkpoint": ckpt,
                "leaves": len(got[ckpt]),
            }
        )
    )
    print(
        f"captured {len(got[ckpt])} leaves at {ckpt} (prompt {n_prompt['n']})",
        flush=True,
    )
    return 0


def compare(a: argparse.Namespace) -> int:
    import numpy as np

    A = dict(np.load(a.a))
    B = dict(np.load(a.b))
    rep = group_diffs(A, B)
    for k, v in rep.items():
        print(
            f"{k:22s} n={v['n']:4d} max_abs={v['max_abs']:.6g} (ref max {v['max_abs_ref']:.4g}) mismatch={len(v['shape_mismatch'])}"
        )
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))
    return 1 if any(v["shape_mismatch"] for v in rep.values()) else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--model", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--no-inline", action="store_true")
    c.add_argument("--target", type=int, default=1493)
    c.add_argument("--words", type=int, default=700)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--json")
    args = ap.parse_args()
    if args.cmd == "compare":
        return compare(args)
    return asyncio.run(capture(args))


if __name__ == "__main__":
    sys.exit(main())
