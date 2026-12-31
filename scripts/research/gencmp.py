#!/usr/bin/env python3
"""Generic-family engine comparison: one server session per (engine, model), fail closed.

  gencmp.py prompts --model DIR --out P.json          (CPU: the identical prompt set for every engine)
  gencmp.py run --engine E --model DIR --prompts P.json --out R.jsonl [--reps 3]

Cells per rep (rep 0 is the warmup, kept in the file with warmup=true):
  d1k     one 1K-token prompt, 256 new tokens, then the same prompt again (cached TTFT)
  c4/c8   4 / 8 distinct 1K prompts at once, 128 new tokens each (aggregate tok/s, p50/p95 latency)
  long    one ~30K-token prompt, 128 new tokens, then the same prompt again (cached TTFT)
Greedy, thinking off, streaming. Any failed / incomplete request, missing usage or too-short output exits 1
at once (the server is killed with SIGKILL on every exit path).
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify.hermetic import server_env  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from yunshu_verify import paths as host  # noqa: E402

COMP = host.BUILD_ROOT / "competitors"
COMP2 = host.FULLCMP_ROOT / "competitors-1124"
BINS = {
    "mlxserve": str(COMP / "mlxserve-bin/26.11.1/mlx-serve-macos-arm64/mlx-serve"),
    "mlxvlm": str(COMP2 / "venvs/mlx-vlm-0.8.0/bin/python"),
    "omlx": str(COMP2 / "venvs/omlx-0.8.3/bin/omlx"),
    "mlxlm": str(COMP / "venvs/mlx-lm-0.32.2/bin/mlx_lm.server"),
}
GEMMA_DRAFTER = str(host.MODELS_PRIMARY / "gemma-4-E4B-it-assistant-bf16")
NO_THINK = {"enable_thinking": False}
CELL_TOKENS = {"d1k": 1024, "c": 1024, "long": 30000}
MAX_NEW = {"d1k": 256, "c": 128, "long": 128}
MIN_NEW = (
    32  # fewer tokens than this = the model stopped early: no decode rate to report
)

TOPICS = [
    "harbor logistics",
    "alpine weather stations",
    "ceramic glazing",
    "tram scheduling",
    "orchard irrigation",
    "bridge inspection",
    "library cataloguing",
    "glacier surveys",
    "textile dyeing",
    "satellite telemetry",
    "bakery supply chains",
    "lighthouse upkeep",
]
VERBS = [
    "recorded",
    "reviewed",
    "postponed",
    "measured",
    "approved",
    "rejected",
    "archived",
    "scheduled",
]


def make_text(seed: int, n_tokens: int, chars_per_token: float) -> str:
    rnd = random.Random(seed)
    out, size, target = [], 0, int(n_tokens * chars_per_token)
    while size < target:
        s = (
            f"On day {rnd.randint(1, 900)} the {rnd.choice(TOPICS)} team {rnd.choice(VERBS)} "
            f"{rnd.randint(2, 99)} items near sector {rnd.choice('ABCDEFGH')}{rnd.randint(1, 60)} "
            f"and noted that {rnd.choice(TOPICS)} costs changed by {rnd.randint(1, 40)} percent."
        )
        out.append(s)
        size += len(s) + 1
    return " ".join(out)


def build_prompts(model: str, seeds: int = 12) -> dict:
    ratio = 4.0
    tok = None
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
    except Exception as exc:  # noqa: BLE001
        print(
            f"tokenizer unavailable ({exc!r}); chars/token heuristic", file=sys.stderr
        )
    if tok is not None:
        sample = make_text(1, 2000, 4.0)
        ratio = len(sample) / max(1, len(tok.encode(sample, add_special_tokens=False)))

    def fit(seed: int, n: int) -> str:
        text = make_text(seed, n, ratio)
        if tok is None:
            return text
        for _ in range(6):
            have = len(tok.encode(text, add_special_tokens=False))
            if abs(have - n) <= max(8, n // 200):
                break
            text = make_text(seed, int(n * n / have), ratio)
        return text

    suffix = "\n\nWrite a long, detailed, multi-paragraph analysis of the log above. Do not stop early."
    # (seed, rep) -> prompt text; reps 0..3, c8 needs 8 distinct short prompts per rep
    short = {
        f"{r}:{i}": fit(1000 + r * 20 + i, 1000) + suffix
        for r in range(4)
        for i in range(8)
    }
    long_ = {f"{r}": fit(5000 + r, 29800) + suffix for r in range(4)}
    return {"model": model, "chars_per_token": ratio, "short": short, "long": long_}


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def parse_stream(lines, t0: float, clock=time.perf_counter) -> dict:
    """Consume SSE lines (bytes/str). Fail closed: no [DONE], no finish_reason or no tokens raises."""
    first = last = None
    chunks = reasoning_chars = 0
    usage = None
    done = False
    finish = None
    text = []
    for raw in lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            done = True
            break
        obj = json.loads(body)
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices") or []:
            d = ch.get("delta") or {}
            piece = d.get("content") or ""
            rpiece = d.get("reasoning_content") or d.get("reasoning") or ""
            if piece or rpiece:
                now = clock()
                first = first if first is not None else now
                last = now
                chunks += 1
                text.append(piece)
                reasoning_chars += len(rpiece)
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    if not done or finish is None or first is None:
        raise RuntimeError(
            f"incomplete stream (done={done} finish={finish} first={first})"
        )
    src = "usage"
    n = (usage or {}).get("completion_tokens")
    if not n:
        src, n = "chunks", chunks
    return {
        "ttft_s": first - t0,
        "total_s": last - t0,
        "decode_s": last - first,
        "tokens": int(n),
        "tokens_source": src,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        ),
        "finish": finish,
        "reasoning_chars": reasoning_chars,
        "sample": "".join(text)[:120],
        "text": "".join(text),
        "text_sha": hashlib.sha1("".join(text).encode()).hexdigest(),
    }


def request(
    port: int, model: str, prompt, max_new: int, timeout: float = 900.0
) -> dict:
    """``prompt``: a user text, or a full messages list (multi-turn cells)."""
    body = {
        "model": model,
        "messages": prompt
        if isinstance(prompt, list)
        else [{"role": "user", "content": prompt}],
        "max_tokens": max_new,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": NO_THINK,
        "enable_thinking": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        r = parse_stream(resp, t0)
    r["t_end"] = time.perf_counter()
    r["t_start"] = t0
    if r["tokens"] < MIN_NEW:
        raise RuntimeError(
            f"only {r['tokens']} tokens generated (finish={r['finish']}): {r['sample']!r}"
        )
    r["tok_s"] = (
        (r["tokens"] - 1) / r["decode_s"] if r["decode_s"] > 0 else float("nan")
    )
    return r


def free_port(port: int) -> None:
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"port {port} already in use")


def launch(
    engine: str, model: str, port: int, home: Path
) -> tuple[list[str], dict, dict]:
    """(argv, env, flags) for one server. Models that engine can't serve fail at readiness, loudly."""
    base = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "HF_HUB_OFFLINE": "1",
        "NO_PROXY": "127.0.0.1",
    }
    p = str(port)
    name = Path(model).name
    if engine in ("yunshu", "yunshu-prev"):
        env = {
            **base,
            "PYTHONPATH": os.environ.get("GENCMP_YUNSHU_SRC", str(ROOT / "python")),
        }
        if os.environ.get(
            "GENCMP_DYLD"
        ):  # the Metal interposer (gpu_window logs busy / idle / dispatches per round)
            env["DYLD_INSERT_LIBRARIES"] = os.environ["GENCMP_DYLD"]
        return (
            [
                host.PYTHON,
                "-m",
                "yunshu_cli",
                "serve",
                "--model",
                model,
                "--host",
                "127.0.0.1",
                "--port",
                p,
                "--no-console",
            ],
            env,
            {"defaults": True},
        )
    if engine == "mlxvlm":
        return (
            [
                BINS["mlxvlm"],
                "-m",
                "mlx_vlm.server",
                "--model",
                model,
                "--host",
                "127.0.0.1",
                "--port",
                p,
            ],
            {**base, "APC_ENABLED": "1"},
            {"APC_ENABLED": 1, "note": "prefix cache is off by default; turned on"},
        )
    if engine in ("mlxserve", "mlxserve-exact", "mlxserve-nopld", "mlxserve-drafter"):
        argv = [
            BINS["mlxserve"],
            "serve",
            "--model",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            p,
            "--ctx-size",
            "36864",
            "--max-concurrent",
            "8",
        ]
        flags = {"ctx_size": 36864, "max_concurrent": 8, "pld": "default on"}
        if engine == "mlxserve-exact":
            argv += ["--no-decode-attn-quant"]
            flags["no_decode_attn_quant"] = True
        if engine == "mlxserve-nopld":
            argv += ["--no-decode-attn-quant", "--no-pld"]
            flags["pld"] = "off"
        if engine == "mlxserve-drafter":
            argv += ["--drafter", GEMMA_DRAFTER]
            flags["drafter"] = GEMMA_DRAFTER
        return argv, base, flags
    if engine == "omlx":
        (home / "omlx-models").mkdir(parents=True, exist_ok=True)
        link = home / "omlx-models" / name
        if not link.exists():
            link.symlink_to(model)
        argv = [
            BINS["omlx"],
            "serve",
            "--model-dir",
            str(home / "omlx-models"),
            "--host",
            "127.0.0.1",
            "--port",
            p,
            "--max-concurrent-requests",
            "8",
            "--memory-guard-gb",
            "96",
            "--paged-ssd-cache-dir",
            str(home / "omlx-ssd"),
            "--paged-ssd-cache-max-size",
            "20GB",
            "--hot-cache-max-size",
            "8GB",
            "--no-hf-cache",
            "--base-path",
            str(home / "omlx-base"),
            "--log-level",
            "info",
        ]
        return (
            argv,
            base,
            {"max_concurrent": 8, "hot_cache": "8GB", "ssd_cache": "20GB"},
        )
    if engine == "mlxlm":
        (home / ".cache/huggingface/hub").mkdir(parents=True, exist_ok=True)
        argv = [
            BINS["mlxlm"],
            "--model",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            p,
            "--max-tokens",
            "8192",
            "--chat-template-args",
            json.dumps(NO_THINK),
            "--decode-concurrency",
            "8",
            "--prompt-concurrency",
            "8",
        ]
        return argv, base, {"decode_concurrency": 8}
    raise SystemExit(f"unknown engine {engine}")


def served_name(engine: str, model: str, port: int) -> str:
    if engine in ("mlxvlm", "mlxlm"):
        return model
    names: list[str] = []
    for _ in range(10):  # a lazily loaded model lists nothing until its first request
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/v1/models", timeout=30
        ) as r:
            names = [d["id"] for d in json.load(r)["data"]]
        if names:
            break
        time.sleep(3)
    if not names:
        return Path(model).name
    for n in names:
        if Path(model).name in n:
            return n
    return names[0]


def wait_ready(proc: subprocess.Popen, port: int, limit: float = 900.0) -> None:
    t0 = time.time()
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/v1/models", timeout=5
            ) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    raise RuntimeError("server not ready")


def wait_serving(
    engine: str, model: str, port: int, name: str, limit: float = 900.0
) -> None:
    """Block until a tiny completion succeeds: /v1/models answers before some servers finish loading."""
    t0 = time.time()
    last = None
    while time.time() - t0 < limit:
        try:
            body = json.dumps(
                {
                    "model": name,
                    "messages": [{"role": "user", "content": "Hi"}],
                    "max_tokens": 2,
                    "temperature": 0,
                }
            ).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                body,
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status == 200:
                    r.read()
                    return
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(3)
    raise RuntimeError(f"server never served a request: {last!r}")


def cell_d1k(port, name, prompts, rep):
    p = prompts["short"][f"{rep}:0"]
    a = request(port, name, p, MAX_NEW["d1k"])
    b = request(port, name, p, MAX_NEW["d1k"])
    if a["text_sha"] != b["text_sha"]:
        raise RuntimeError("resend text differs from the cold text (1K)")
    return [
        {"cell": "d1k", "kind": "cold", **a},
        {"cell": "d1k", "kind": "cached", **b},
    ]


def cell_conc(port, name, prompts, rep, n):
    ps = [prompts["short"][f"{rep}:{i}"] for i in range(n)]
    with cf.ThreadPoolExecutor(n) as ex:
        t0 = time.perf_counter()
        res = list(ex.map(lambda q: request(port, name, q, MAX_NEW["c"]), ps))
    wall = max(r["t_end"] for r in res) - t0
    lats = [r["t_end"] - r["t_start"] for r in res]
    return [
        {
            "cell": f"c{n}",
            "kind": "agg",
            "n": n,
            "wall_s": wall,
            "agg_tok_s": sum(r["tokens"] for r in res) / wall,
            "lat_p50": statistics.median(lats),
            "lat_p95": pct(lats, 0.95),
            "per_req_tok_s": statistics.mean(r["tok_s"] for r in res),
            "tokens": sum(r["tokens"] for r in res),
            "prompt_tokens": res[0]["prompt_tokens"],
            "ttft_s": statistics.median(r["ttft_s"] for r in res),
            "reasoning_chars": sum(r["reasoning_chars"] for r in res),
            "tokens_source": res[0]["tokens_source"],
        }
    ]


def cell_long(port, name, prompts, rep):
    p = prompts["long"][str(rep)]
    a = request(port, name, p, MAX_NEW["long"], timeout=1500)
    b = request(port, name, p, MAX_NEW["long"], timeout=1500)
    if a["text_sha"] != b["text_sha"]:
        raise RuntimeError("resend text differs from the cold text (30K)")
    return [
        {"cell": "long", "kind": "cold", **a},
        {"cell": "long", "kind": "cached", **b},
    ]


CUT_ASK = "\n\nSummarise the log above in detail, team by team."


def _cut(text: str, tokens: int, chars_per_token: float) -> str:
    """A prefix of ``text`` of about ``tokens`` tokens, closed with an instruction (a cut log alone gets a one-line reply)."""
    return text[: int(tokens * chars_per_token)] + CUT_ASK


def cell_gpuwin(port, name, prompts, rep):
    """One 1K prompt, 320 new tokens: rounds 40..80 of the decode are the interposer's measured window."""
    r = request(port, name, prompts["short"][f"{rep}:0"], 320)
    return [{"cell": "gpuwin", "kind": "decode", **r}]


def cell_cold8k(port, name, prompts, rep):
    """8K prompt cold, then the same prompt again: the resend must reproduce the cold text exactly."""
    p = _cut(prompts["long"][str(rep)], 8000, prompts["chars_per_token"])
    a = request(port, name, p, MAX_NEW["d1k"], timeout=900)
    b = request(port, name, p, MAX_NEW["d1k"], timeout=900)
    if a["text_sha"] != b["text_sha"]:
        raise RuntimeError("resend text differs from the cold text (8K)")
    return [
        {"cell": "cold8k", "kind": "cold", **a},
        {"cell": "cold8k", "kind": "cached", **b},
    ]


QUESTIONS = (
    None,
    "Now list the three most frequent teams in that log.",
    "Summarise your last answer in two sentences.",
)


def cell_chat(port, name, prompts, rep, tokens):
    """Three turns of one chat: turn N+1 = turn N's messages + its reply + a new question."""
    first = _cut(prompts["long"][str(rep)], tokens, prompts["chars_per_token"])
    msgs = [{"role": "user", "content": first}]
    out = []
    for turn, q in enumerate(QUESTIONS, start=1):
        if q:
            msgs = [*msgs, {"role": "user", "content": q}]
        r = request(port, name, msgs, MAX_NEW["d1k"], timeout=1500)
        out.append({"cell": f"chat{tokens // 1000}k", "kind": f"t{turn}", **r})
        msgs = [*msgs, {"role": "assistant", "content": r["text"]}]
    return out


def cell_mem(port, name, prompts, rep, n=100):
    """n distinct ~1K prompts one after another; the cache overview (bytes, entries) every 10 requests."""
    base = prompts["short"][f"{rep}:0"]
    snaps = []
    for i in range(n):
        request(port, name, f"[{rep}-{i}] " + base, 32)
        if i % 10 == 9:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/v1/yunshu/cache/tiers?entries=0", timeout=60
            ) as resp:
                snaps.append({"after": i + 1, "overview": json.loads(resp.read())})
    return [
        {"cell": "mem", "kind": "snaps", "snaps": snaps, "ttft_s": 0.0, "tokens": n}
    ]


def run(args) -> int:
    prompts = json.loads(Path(args.prompts).read_text())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    home = Path(args.home or host.BUILD_ROOT / "gencmp" / "home" / args.engine)
    home.mkdir(parents=True, exist_ok=True)
    port = args.port
    free_port(port)
    argv, env, flags = launch(args.engine, args.model, port, home)
    log = open(out.with_suffix(".server.log"), "w")
    proc = subprocess.Popen(
        argv,
        env=server_env(declared=env),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    rc = 0
    try:
        wait_ready(proc, port)
        name = served_name(args.engine, args.model, port)
        wait_serving(args.engine, args.model, port, name)
        meta = {
            "record": "meta",
            "engine": args.engine,
            "model": args.model,
            "served_name": name,
            "argv": argv,
            "flags": flags,
            "chars_per_token": prompts["chars_per_token"],
            "t": time.time(),
        }
        with open(out, "w") as fh:
            fh.write(json.dumps(meta) + "\n")
            cells = args.cells.split(",")
            for rep in range(args.reps + 1):
                for c in cells:
                    t0 = time.time()
                    if c == "d1k":
                        recs = cell_d1k(port, name, prompts, rep)
                    elif c in ("c4", "c8"):
                        recs = cell_conc(port, name, prompts, rep, int(c[1:]))
                    elif c == "long":
                        recs = cell_long(port, name, prompts, rep)
                    elif c == "cold8k":
                        recs = cell_cold8k(port, name, prompts, rep)
                    elif c in ("chat8k", "chat30k"):
                        recs = cell_chat(port, name, prompts, rep, int(c[4:-1]) * 1000)
                    elif c == "gpuwin":
                        recs = cell_gpuwin(port, name, prompts, rep)
                    elif c == "mem":
                        recs = cell_mem(port, name, prompts, rep)
                    else:
                        raise SystemExit(f"bad cell {c}")
                    for r in recs:
                        r.pop("text", None)
                        r.update(
                            record="cell", engine=args.engine, rep=rep, warmup=rep == 0
                        )
                        fh.write(json.dumps(r) + "\n")
                    fh.flush()
                    print(
                        f"rep {rep} {c} ok in {time.time() - t0:.1f}s: "
                        + ", ".join(
                            f"{r.get('tok_s', r.get('agg_tok_s', 0)):.1f} tok/s ttft={r.get('ttft_s', 0):.2f}"
                            for r in recs
                        ),
                        flush=True,
                    )
            if (
                "gpuwin" in args.cells.split(",")
                and "GPU window (" not in out.with_suffix(".server.log").read_text()
            ):
                raise RuntimeError(
                    "no 'GPU window' line in the server log (the interposer did not load)"
                )
            fh.write(json.dumps({"record": "done"}) + "\n")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: {exc!r}", flush=True)
        rc = 1
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prompts")
    a.add_argument("--models", nargs="+", required=True)
    a.add_argument("--outdir", required=True)
    r = sub.add_parser("run")
    r.add_argument("--engine", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--prompts", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--cells", default="d1k,c4,c8,long")
    r.add_argument("--port", type=int, default=18990)
    r.add_argument("--home")
    args = ap.parse_args()
    if args.cmd == "prompts":
        for m in args.models:
            out = Path(args.outdir) / (Path(m).name + ".json")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(build_prompts(m)))
            print("wrote", out, flush=True)
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
