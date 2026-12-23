"""What an edit below the tip of a long prompt costs today (B-194): the ``apc_fork_below_tip`` cell on one server.

  apc_fork_cost.py --model M --out F.json [--tokens 60000]

Per edit point (25 / 50 / 90 % of the prompt): cached tokens, tokens prefilled again and the first-token time against
the cold run. Exit 1 when the cell fails (a cold request with a hit, or a hit past the shared prefix)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    import httpx
    import tfbench as t

    from yunshu_verify.executors import Ctx, apc_fork
    from yunshu_verify.spec import parse_cell

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=60_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not Path(a.model).is_dir():
        print(f"no model at {a.model}", file=sys.stderr)
        return 2
    cell = parse_cell(
        "apc_fork",
        {
            "covers": ["feature:apc_prefix_cache@batch"],
            "level": "L2",
            "kind": "apc_fork_below_tip",
            "target": ["server"],
            "est_s": 1200,
            "tokens": a.tokens,
        },
        __file__,
    )
    s = t.Srv("yunshu", {}, "apc-fork", model=a.model)
    try:
        client = httpx.Client(base_url=s.url, headers={"Authorization": "Bearer k"})
        ctx = Ctx(client=client, model={"id": s.model}, vars={"model": s.model})
        got = apc_fork.run(cell, ctx)
    finally:
        s.kill()
    out = {"outcome": got.status, "reasons": got.reasons, "evidence": got.evidence}
    Path(a.out).write_text(json.dumps(out))
    print(json.dumps(out))
    return 1 if got.status == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
