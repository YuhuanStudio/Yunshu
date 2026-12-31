"""Served teacher-forced logprob capture and comparison of two source trees (arithmetic changes without KLD capture hooks).

capture:  served_prompt_kl.py capture --tree TREE --model DIR --out FILE.json [--topk 20] [--port 18996]
  starts `yunshu serve` from TREE (killed on exit), posts every corpus text to /v1/completions with prompt_logprobs=TOPK and
  max_tokens=1, stores per prompt the token id, its logprob and the top-k (id, logprob) of every position. Fails closed on any
  missing / short answer.
compare:  served_prompt_kl.py compare BASE.json CAND.json
  per prompt and overall: mean / p99 / max |delta logprob| of the actual token, top-1 agreement, mean and p99 KL(base || cand)
  over the base top-k renormalised on the tokens both arms list (the tail beyond top-k is not seen), Delta ppl.
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PY = host.PYTHON
CORPUS = [  # (name, source file relative to the repo, characters)
    ("short", "docs/ARCHITECTURES.md", 1200),
    ("mid", "docs/ARCHITECTURES.md", 6000),
    ("long", "frontend/docs/guides/configuration.mdx", 30000),
]


def corpus(root: Path = REPO) -> list[dict]:
    out = []
    for name, rel, chars in CORPUS:
        text = (root / rel).read_text()[:chars]
        if len(text) < chars // 2:
            raise SystemExit(f"corpus file {rel} too short for {name}")
        out.append({"name": name, "text": text})
    return out


def kl_topk(base: list[dict], cand: list[dict]) -> float:
    """KL(base || cand) over the tokens both top-k lists hold, each renormalised on that shared set (0 when disjoint)."""
    b = {x["token_id"]: x["logprob"] for x in base}
    c = {x["token_id"]: x["logprob"] for x in cand}
    shared = [t for t in b if t in c]
    if not shared:
        return 0.0
    zb = math.log(sum(math.exp(b[t]) for t in shared))
    zc = math.log(sum(math.exp(c[t]) for t in shared))
    return sum(math.exp(b[t] - zb) * ((b[t] - zb) - (c[t] - zc)) for t in shared)


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))] if s else 0.0


def compare(base: dict, cand: dict) -> dict:
    rows = {}
    allx: dict[str, list] = {"d": [], "kl": [], "agree": [], "nll_b": [], "nll_c": []}
    for name in base:
        if name not in cand:
            raise SystemExit(f"prompt {name} missing in the candidate")
        b, c = base[name], cand[name]
        if len(b) != len(c) or any(
            x["token_id"] != y["token_id"] for x, y in zip(b, c, strict=True)
        ):
            raise SystemExit(
                f"prompt {name}: token streams differ (tokenization changed)"
            )
        d = [abs(x["logprob"] - y["logprob"]) for x, y in zip(b, c, strict=True)]
        kl = [kl_topk(x["top"], y["top"]) for x, y in zip(b, c, strict=True)]
        agree = [
            1.0
            if (
                x["top"]
                and y["top"]
                and x["top"][0]["token_id"] == y["top"][0]["token_id"]
            )
            else 0.0
            for x, y in zip(b, c, strict=True)
        ]
        nb = [-x["logprob"] for x in b]
        nc = [-y["logprob"] for y in c]
        rows[name] = {
            "tokens": len(b),
            "mean_abs_dlogprob": sum(d) / len(d),
            "p99_abs_dlogprob": pct(d, 0.99),
            "max_abs_dlogprob": max(d),
            "mean_kl": sum(kl) / len(kl),
            "p99_kl": pct(kl, 0.99),
            "top1_agree": sum(agree) / len(agree),
            "d_ppl": math.exp(sum(nc) / len(nc)) - math.exp(sum(nb) / len(nb)),
        }
        for k, v in (
            ("d", d),
            ("kl", kl),
            ("agree", agree),
            ("nll_b", nb),
            ("nll_c", nc),
        ):
            allx[k] += v
    rows["all"] = {
        "tokens": len(allx["d"]),
        "mean_abs_dlogprob": sum(allx["d"]) / len(allx["d"]),
        "p99_abs_dlogprob": pct(allx["d"], 0.99),
        "max_abs_dlogprob": max(allx["d"]),
        "mean_kl": sum(allx["kl"]) / len(allx["kl"]),
        "p99_kl": pct(allx["kl"], 0.99),
        "top1_agree": sum(allx["agree"]) / len(allx["agree"]),
        "d_ppl": math.exp(sum(allx["nll_c"]) / len(allx["nll_c"]))
        - math.exp(sum(allx["nll_b"]) / len(allx["nll_b"])),
    }
    return rows


def parse_scores(scores: list, topk: int) -> list[dict]:
    if not isinstance(scores, list) or len(scores) < 2 or scores[0] is not None:
        raise SystemExit("prompt_logprobs missing or malformed in the answer")
    out = []
    for s in scores[1:]:
        if not s or "logprob" not in s:
            raise SystemExit("a position has no logprob")
        out.append(
            {
                "token_id": s["token_id"],
                "logprob": s["logprob"],
                "top": [
                    {"token_id": t["token_id"], "logprob": t["logprob"]}
                    for t in (s.get("top_logprobs") or [])[:topk]
                ],
            }
        )
    return out


def capture(a: argparse.Namespace) -> int:
    import httpx

    home = f"{host.BUILD_ROOT}/agentload-home-spkl-{a.port}"
    os.makedirs(home, exist_ok=True)
    env = dict(
        _hermetic.scrub()[0],
        HOME=home,
        YUNSHU_HOME=home + "/.yunshu",
        YUNSHU_APC_DISK="0",
        YUNSHU_CONSOLE="0",
        YUNSHU_AUTH_DISABLED="true",
        PYTHONPATH=str(Path(a.tree) / "python"),
    )
    log = Path(a.out).with_suffix(".server.log").open("w")  # noqa: SIM115 (closed with the process)
    srv = subprocess.Popen(
        [PY, "-m", "yunshu_cli", "serve", "-m", a.model, "--port", str(a.port)],
        env=_hermetic.server_env(declared=env),
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        url = f"http://127.0.0.1:{a.port}"
        for _ in range(360):
            if srv.poll() is not None:
                raise SystemExit("server died; see " + log.name)
            try:
                if httpx.get(url + "/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2)
        else:
            raise SystemExit("server never became healthy")
        name = httpx.get(url + "/v1/models", timeout=10).json()["data"][0]["id"]
        result = {}
        for item in corpus():
            r = httpx.post(
                url + "/v1/completions",
                json={
                    "model": name,
                    "prompt": item["text"],
                    "max_tokens": 1,
                    "temperature": 0,
                    "prompt_logprobs": a.topk,
                },
                timeout=1800,
            )
            r.raise_for_status()
            result[item["name"]] = parse_scores(
                r.json()["choices"][0].get("prompt_logprobs"), a.topk
            )
            print(
                f"captured {item['name']}: {len(result[item['name']])} positions",
                flush=True,
            )
        Path(a.out).write_text(json.dumps(result))
        print("complete: true")
        return 0
    finally:
        srv.kill()
        srv.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--tree", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--topk", type=int, default=20)
    c.add_argument("--port", type=int, default=18996)
    k = sub.add_parser("compare")
    k.add_argument("base")
    k.add_argument("cand")
    a = ap.parse_args()
    if a.cmd == "capture":
        return capture(a)
    rows = compare(
        json.loads(Path(a.base).read_text()), json.loads(Path(a.cand).read_text())
    )
    for name, r in rows.items():
        print(
            name,
            json.dumps(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}
            ),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
