"""Prompt-copy A/B (any layer kind; --env picks the drafting mode): code-edit prompts at 1K / 8K / 32K, base tree vs candidate tree vs candidate with copy off.

One gpuq job; one server resident at a time (the 77 GB Flash-Next pack cannot be held twice), arms visited ABBA over two passes so
drift hits every arm alike. Per (size, ask) prompt and arm: decode tokens/s of greedy streamed replies, tokens per round
(completion tokens over the engine's spec rounds), copy rounds and tokens, and the token strings. Identity: every arm's reply equals the
others' (copy on == copy off == base), and the candidate's concurrent replies equal its solo ones.

  fn_copy_ab.py --model-dir DIR --base-tree T0 --cand-tree T1 --out DIR [--ctx 1024,8192,32768] [--reps 2] [--concurrent 4]
Exit 0 only when every identity check passed and every arm finished; the JSON is written either way.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from yunshu_verify.target import Server  # noqa: E402
from yunshu_verify.tokensize import fit  # noqa: E402

STDLIB = (
    "argparse",
    "inspect",
    "typing",
    "dataclasses",
    "enum",
    "shutil",
    "subprocess",
    "tarfile",
    "zipfile",
    "pathlib",
)
ASKS = {
    "verbatim": "Reprint the first 80 lines of the Python module above exactly as written, with no commentary.",
    "edit": "Reprint the first 80 lines of the Python module above, adding a one-line comment above every def and class, and change nothing else.",
    "gen": "Ignore the module above and write a brand new, unrelated Python module that implements a thread-safe LRU cache with type hints and unit tests.",
}
MAX_TOKENS = 256


def corpus_lines() -> list[str]:
    lines: list[str] = []
    for name in STDLIB:
        spec = importlib.util.find_spec(name)
        assert spec and spec.origin, name
        lines += Path(spec.origin).read_text().splitlines(True)
    return lines


def prompt_of(lines: list[str], n: int, ask: str) -> str:
    return (
        "Here is a Python module:\n\n```python\n" + "".join(lines[:n]) + "```\n\n" + ask
    )


def stream(client, model: str, text: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "enable_thinking": False,
        "logprobs": True,
        "top_logprobs": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.monotonic()
    first = last = None
    toks: list[str] = []
    lps: list[float] = []
    usage: dict = {}
    xobj = None
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        if r.status_code != 200:
            raise RuntimeError(f"chat -> {r.status_code}: {r.read()[:200]!r}")
        for line in r.iter_lines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            xobj = ev.get("x_yunshu", xobj)
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                got = [
                    t.get("token", "")
                    for t in (ch.get("logprobs") or {}).get("content") or []
                ]
                if got:
                    last = time.monotonic()
                    first = first or last
                toks += got
                lps += [
                    t.get("logprob", 0.0)
                    for t in (ch.get("logprobs") or {}).get("content") or []
                ]
    if first is None or last is None or len(toks) < 2:
        raise RuntimeError("the stream produced too few tokens")
    spec = (xobj or {}).get("speculative") or {}
    n = int(usage.get("completion_tokens") or len(toks))
    rounds = int(spec.get("rounds") or 0)
    return {
        "tps": (len(toks) - 1) / (last - first) if last > first else 0.0,
        "ttft_s": first - t0,
        "tokens": n,
        # tokens AND chosen-token logprobs: a wider window can pick the same token and round its logprob differently
        "digest": hashlib.sha256(
            ("\x00".join(toks) + "\x01" + repr(lps)).encode()
        ).hexdigest()[:16],
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "rounds": rounds,
        "tok_per_round": n / rounds if rounds else None,
        "drafted": spec.get("drafted") or 0,
        "accepted": spec.get("accepted") or 0,
        "copy_rounds": (spec.get("copy") or {}).get("rounds", 0),
        "copy_tokens": (spec.get("copy") or {}).get("tokens", 0),
        "mode": spec.get("mode"),
    }


def counter(client, model: str):
    def count(text: str) -> int:
        r = client.post(
            "/v1/messages/count_tokens",
            json={"model": model, "messages": [{"role": "user", "content": text}]},
            timeout=600,
        )
        r.raise_for_status()
        return int(r.json()["input_tokens"])

    return count


def run_arm(name: str, tree: str, env: dict, a, sizes: dict | None, out: Path) -> dict:
    srv = Server(Path(a.model_dir), env, out / f"server-{name}.log", tree=Path(tree))
    try:
        srv.wait_ready()
        client, model = srv.client(), srv.model_id
        lines = corpus_lines()
        if sizes is None:
            count = counter(client, model)
            sizes = {}
            for target in a.ctx:
                n, _text, toks = fit(
                    target, count, lambda k: prompt_of(lines, k, ASKS["verbatim"])
                )
                sizes[target] = n
                print(f"[{name}] ctx {target}: {n} lines = {toks} tokens", flush=True)
        stream(client, model, "Say hello.")  # warm-up
        res: dict[str, list] = {}
        for target, n in sizes.items():
            for ask, ask_text in ASKS.items():
                text = prompt_of(lines, n, ask_text)
                key = f"{target}:{ask}"
                res[key] = [stream(client, model, text) for _ in range(a.reps)]
                r0 = res[key][0]
                print(
                    f"[{name}] {key}: {statistics.median(r['tps'] for r in res[key]):.1f} tok/s, {r0['tok_per_round']} tok/round, copy {r0['copy_rounds']}",
                    flush=True,
                )
        conc = {}
        if a.concurrent and name != "base":
            n = sizes[sorted(sizes)[min(1, len(sizes) - 1)]]
            asks = list(ASKS)
            texts = [
                prompt_of(lines, n, ASKS[asks[i % len(asks)]])
                for i in range(a.concurrent)
            ]
            with cf.ThreadPoolExecutor(a.concurrent) as pool:
                t0 = time.monotonic()
                got = list(pool.map(lambda t: stream(srv.client(), model, t), texts))
                wall = time.monotonic() - t0
            conc = {
                "asks": [asks[i % len(asks)] for i in range(a.concurrent)],
                "digests": [g["digest"] for g in got],
                "total_tps": sum(g["tokens"] for g in got) / wall,
                "copy_rounds": [g["copy_rounds"] for g in got],
            }
        return {"sizes": sizes, "res": res, "conc": conc}
    finally:
        srv.stop()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--base-tree", required=True)
    ap.add_argument("--cand-tree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", default="1024,8192,32768")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--concurrent", type=int, default=4)
    ap.add_argument(
        "--base-has-copy",
        action="store_true",
        help="the base tree already copies for this drafter (Qwen3.5 DFlash): base copy rounds are expected, not a failure; "
        "copy rounds with copy off still are",
    )
    ap.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="server setting for every arm (e.g. YUNSHU_DRAFT=mtp for the Qwen3.5 head rows, YUNSHU_NGRAM_DEFAULT=1 for the dense / generic layers)",
    )
    a = ap.parse_args()
    common = dict(kv.split("=", 1) for kv in a.env)
    a.ctx = [int(x) for x in a.ctx.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import subprocess

    head = subprocess.run(
        ["git", "-C", a.cand_tree, "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", a.cand_tree, "status", "--short", "python"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    print(f"TREE cand head={head} dirty={bool(dirty)} base={a.base_tree}", flush=True)
    arms = {
        "base": (a.base_tree, dict(common)),
        "cand": (a.cand_tree, dict(common)),
        "off": (a.cand_tree, {**common, "YUNSHU_SPEC_COPY_ROWS": "0"}),
    }
    order = ["base", "cand", "off", "off", "cand", "base"]  # ABBA over two passes
    results: dict[str, list] = {k: [] for k in arms}
    sizes = None
    for name in order:
        tree, env = arms[name]
        r = run_arm(name, tree, env, a, sizes, out)
        sizes = sizes or r["sizes"]
        results[name].append(r)
        (out / "partial.json").write_text(json.dumps(results, indent=1))
    verdict, report = compare(results, a.base_has_copy)
    (out / "result.json").write_text(
        json.dumps(
            {"results": results, "report": report, "failures": verdict}, indent=1
        )
    )
    print(json.dumps(report, indent=1))
    for f in verdict:
        print("FAIL:", f)
    print("RESULT", "PASS" if not verdict else "FAIL")
    return 0 if not verdict else 1


def compare(results: dict, base_has_copy: bool = False) -> tuple[list[str], dict]:
    fails: list[str] = []
    report: dict = {}
    keys = results["cand"][0]["res"].keys()
    for key in keys:
        row: dict = {}
        digests = {}
        for arm, runs in results.items():
            tps = [r["tps"] for run in runs for r in run["res"][key]]
            row[arm] = {
                "tps_median": round(statistics.median(tps), 1),
                "tps": [round(t, 1) for t in tps],
            }
            digests[arm] = {r["digest"] for run in runs for r in run["res"][key]}
            c = runs[0]["res"][key][0]
            row[arm].update(
                tok_per_round=c["tok_per_round"],
                copy_rounds=c["copy_rounds"],
                copy_tokens=c["copy_tokens"],
                prompt_tokens=c["prompt_tokens"],
            )
        engaged = {
            arm: max(r["copy_rounds"] for run in runs for r in run["res"][key])
            for arm, runs in results.items()
        }
        if key.endswith(":verbatim") and not engaged["cand"]:
            fails.append(
                f"{key}: the candidate never took a copy round (engagement missing)"
            )
        if engaged["off"] or (engaged["base"] and not base_has_copy):
            fails.append(
                f"{key}: copy rounds with copy off / on the base tree: {engaged}"
            )
        row["speedup_vs_base_pct"] = round(
            (row["cand"]["tps_median"] / row["base"]["tps_median"] - 1) * 100, 1
        )
        row["speedup_vs_off_pct"] = round(
            (row["cand"]["tps_median"] / row["off"]["tps_median"] - 1) * 100, 1
        )
        every = set().union(*digests.values())
        row["identical"] = len(every) == 1
        if len(every) != 1:
            fails.append(f"{key}: replies differ across arms/reps {digests}")
        report[key] = row
    cands = [r["conc"] for r in results["cand"] + results["off"] if r["conc"]]
    solo = {}
    for run in results["cand"]:
        for key, rs in run["res"].items():
            solo[key] = rs[0]["digest"]
    for c in results["cand"]:
        conc = c["conc"]
        if not conc:
            continue
        size = sorted(c["sizes"])[min(1, len(c["sizes"]) - 1)]
        for ask, digest in zip(conc["asks"], conc["digests"], strict=True):
            if digest != solo[f"{size}:{ask}"]:
                fails.append(f"concurrent {size}:{ask} differs from solo")
        report["concurrent"] = {
            "total_tps": round(conc["total_tps"], 1),
            "copy_rounds": conc["copy_rounds"],
        }
    if not cands:
        fails.append("no concurrent run")
    return fails, report


if __name__ == "__main__":
    raise SystemExit(main())
