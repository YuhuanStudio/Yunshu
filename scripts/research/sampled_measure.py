"""One-arm greedy vs sampled decode measurement on one served tree (K-11).

Loads the model once from --src, then per ctx / kind / sampling sends one request and
records decode tok/s and committed tokens per speculative round. Run through gpuq.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

SAMPLING = {
    "greedy": dict(temperature=0, seed=17),
    "t07_p09": dict(temperature=0.7, top_p=0.9, seed=17),
    "qwen": dict(temperature=1.0, top_p=0.95, top_k=20, seed=17),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--ctx", type=int, nargs="+", default=[1024, 8192])
    p.add_argument(
        "--kind", nargs="+", choices=["code", "prose"], default=["code", "prose"]
    )
    p.add_argument(
        "--sampling", nargs="+", choices=list(SAMPLING), default=list(SAMPLING)
    )
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--tokens", type=int, default=384)
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    import tfbench as t

    prompts = {(c, k): t.decode_prompt(k, c, True) for c in a.ctx for k in a.kind}
    t.YUNSHU_SRC = str(a.src.resolve())
    label = f"sampled-measure-{a.out.stem}"
    apc = host.APC_ROOT / label
    env = {
        "YUNSHU_APC_DISK": "0",
        "YUNSHU_APC_MEMORY_GB": "0",
        "YUNSHU_APC_DISK_DIR": str(apc),
        "YUNSHU_DRAFT": t.D,
        "YUNSHU_NEXT_TURN_PREFILL": "off",
        "YUNSHU_CONSOLE": "0",
    }
    env.update(e.split("=", 1) for e in a.env)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    server = t.Srv("yunshu", env, label)
    try:
        t.send(server.url, t.req(server.model, "Say hi.", 16))
        for rep in range(a.reps):
            for ctx in a.ctx:
                for kind in a.kind:
                    for s in a.sampling:
                        # a new seed per rep keeps the prompt cold (no APC: disabled above)
                        extra = dict(SAMPLING[s], seed=17 + rep)
                        row = t.send(
                            server.url,
                            t.req(
                                server.model, prompts[ctx, kind], a.tokens, extra=extra
                            ),
                        )
                        spec = (row.get("xy") or {}).get("speculative") or {}
                        rec = {
                            k: v
                            for k, v in row.items()
                            if k not in ("head", "_text", "lp_tokens", "lps")
                        }
                        rec.update(
                            ctx=ctx,
                            kind=kind,
                            sampling=s,
                            rep=rep,
                            per_round=(row["ct"] - 1) / spec["rounds"]
                            if spec.get("rounds")
                            else None,
                        )
                        with a.out.open("a") as f:
                            f.write(json.dumps(rec) + "\n")
                        print(json.dumps(rec), flush=True)
    finally:
        server.kill()
        shutil.rmtree(apc, ignore_errors=True)
    with a.out.open("a") as f:
        f.write(json.dumps(dict(complete=True)) + "\n")


if __name__ == "__main__":
    main()
