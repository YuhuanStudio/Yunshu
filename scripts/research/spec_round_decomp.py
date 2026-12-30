"""Per-round decomposition of a served speculative decode: MTP head vs DFlash2 drafter on the same prompts (one server per mode, M5 via gpuq).

    spec_round_decomp.py MODEL --mode mtp|dflash|auto --out OUT.json [--drafter DIR] [--kinds prose,code] [--reps 4] [--tree DIR]

One server starts under the metalrt interposer (gpu_window logs "GPU window", "Host time by segment" and the idle split per host segment for rounds
40-80 of a request) with YUNSHU_DRAFT = ``mtp`` / the drafter directory / unset (``auto``). Per prompt kind (speed_vs_stock's prose / code prompts)
``reps`` greedy streams of 256 tokens run; the first of each kind is a warm-up. Per stream: decode tok/s (first token to last), completion tokens and
the round driver's decode steps (rounds), so tokens per round. Per window: wall / busy / idle ms per round and the host time per segment (the
DFlash segments are plan / prebuild (drafter) / verify / tree_commit). The interposer perturbs timing slightly: the table attributes a round, the
decode tok/s column of the same run is the speed. Exits 1 at once when the first stream fails or no window line is logged; the server is killed
with kill -9 on every exit.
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
import ast
import contextlib
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WINDOW = re.compile(
    r"GPU window \((\d+) rounds\): wall ([\d.]+) ms/round, busy ([\d.]+), idle ([\d.]+)"
)
SEGMENTS = re.compile(r"Host time by segment \(ms/round\): (\{.*\})")
IDLE_STEPS = re.compile(r"round driver idle: (\d+) decode steps")
DFLASH_ROW = re.compile(
    r"Round driver DFlash row: (\d+) rounds, ([\d.]+) tokens/round, ([\d.]+) nodes/round.*?(?:(\d+) next chains queued before the readback; )?accepted-length histogram \[([\d, ]+)\]"
)
# the DFlash lane's depth budget pinned to the full chain (optionally the head's bare argmax instead of the selector): the drafter's own
# acceptance, without the budget's reaction to it
FULL_CHAIN_CODE = (
    "import runpy, sys\n"
    "from yunshu_engine import spec_schedule\n"
    "import os\n"
    "PIN = int(os.environ.get('DECOMP_PIN_NODES', 99))\n"
    "spec_schedule.NodeBudget.choose = lambda self, room, ctx=None: min(self.size, PIN, max(0, room))\n"
    "if sys.argv[1] == 'argmax':\n"
    "    from yunshu_engine.arch.qwen4 import flashnext_dflash as fd\n"
    "    import mlx.core as mx\n"
    "    def _argmax(draft, dh, anchor):\n"
    "        return mx.argmax(draft._logits(dh)[0], axis=-1).astype(mx.int32)\n"
    "    fd.selector_chain = _argmax\n"
    "sys.argv = ['yunshu_cli'] + sys.argv[2:]\n"
    "runpy.run_module('yunshu_cli', run_name='__main__')\n"
)

# MOE_PROBE: count the distinct routed experts of each verify forward (scripts/research/moe_overlap_probe.py)
MOE_PROBE_CODE = (
    "import runpy, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "import moe_overlap_probe\n"
    "moe_overlap_probe.install()\n"
    "sys.argv = ['yunshu_cli'] + sys.argv[2:]\n"
    "runpy.run_module('yunshu_cli', run_name='__main__')\n"
)
# DRAW_PROBE: the HC state and top logits of every decoded position (scripts/research/draw_probe.py)
DRAW_PROBE_CODE = MOE_PROBE_CODE.replace("moe_overlap_probe", "draw_probe")


def parse_log(text: str) -> dict:
    """Windows (wall/busy/idle ms per round), host-segment dicts, decode steps per request and DFlash row stats from a server log."""
    windows = [
        {
            "rounds": int(m[1]),
            "wall": float(m[2]),
            "busy": float(m[3]),
            "idle": float(m[4]),
        }
        for m in WINDOW.finditer(text)
    ]
    segments = [ast.literal_eval(m[1]) for m in SEGMENTS.finditer(text)]
    steps = [int(m[1]) for m in IDLE_STEPS.finditer(text)]
    rows = [
        {
            "rounds": int(m[1]),
            "tokens_per_round": float(m[2]),
            "nodes_per_round": float(m[3]),
            "queued": int(m[4] or 0),
            "hist": [int(x) for x in m[5].split(",")],
        }
        for m in DFLASH_ROW.finditer(text)
    ]
    return {
        "windows": windows,
        "segments": segments,
        "steps": steps,
        "dflash_rows": rows,
    }


def depth_acceptance(rows: list[dict]) -> list[float]:
    """P(a round lands at least k drafts), k = 1..: the per-position acceptance, from the rows' accepted-length histograms."""
    size = max((len(r["hist"]) for r in rows), default=0)
    hist = [
        sum(r["hist"][i] if i < len(r["hist"]) else 0 for r in rows)
        for i in range(size)
    ]
    total = sum(hist)
    return [
        round(sum(hist[k:]) / total, 3)
        for k in range(1, size)
        if total and any(hist[k:])
    ]


def median_of(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def summarize(stream_rows: list[dict], log: dict) -> dict:
    """Medians over the measured streams and windows: decode tok/s, tokens per round, wall/busy/idle ms per round and ms per host segment."""
    seg_names = sorted({k for s in log["segments"] for k in s})
    return {
        "decode_tps": median_of([r["decode_tps"] for r in stream_rows]),
        "tokens": median_of([r["completion_tokens"] for r in stream_rows]),
        "ttft_ms": median_of([r["ttft_ms"] for r in stream_rows]),
        "wall_ms_round": median_of([w["wall"] for w in log["windows"]]),
        "busy_ms_round": median_of([w["busy"] for w in log["windows"]]),
        "idle_ms_round": median_of([w["idle"] for w in log["windows"]]),
        "segments_ms_round": {
            n: median_of([s[n] for s in log["segments"] if n in s]) for n in seg_names
        },
        "dflash_tokens_per_round": median_of(
            [r["tokens_per_round"] for r in log["dflash_rows"]]
        ),
        "depth_acceptance": depth_acceptance(log["dflash_rows"]),
        "dflash_next_chains_queued": sum(r["queued"] for r in log["dflash_rows"]),
        "dflash_rounds": sum(r["rounds"] for r in log["dflash_rows"]),
        "dflash_nodes_per_round": median_of(
            [r["nodes_per_round"] for r in log["dflash_rows"]]
        ),
    }


MATH = (
    "A shop sells pencils at 3 for 45 cents and notebooks at 2 dollars each. Maria buys {a} pencils and {b} notebooks, pays with a "
    "{c}-dollar bill and gets her change in quarters. How many quarters does she get? Work it out step by step, then check the "
    "arithmetic a second time and explain each check in full sentences."
)


def prompt_for(svs, kind: str, rep: int, words: int) -> list[dict]:
    """The chat messages of one stream: speed_vs_stock's prose / code prompt (``words`` long for prose), or a short math word problem."""
    if kind == "math":
        user = MATH.format(a=12 + 3 * rep, b=2 + rep, c=20 + 5 * rep)
        return [{"role": "user", "content": user}]
    svs.PROMPT_KIND = kind
    return svs.make_prompt(rep, words) if words else svs.make_prompt(rep)


def free_port(preferred: int) -> int:
    import socket

    for port in [*range(preferred, 18999), *range(18990, preferred)]:
        with socket.socket() as sk:
            if sk.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free port in 18990-18998")


def stream_one(
    url: str, messages: list[dict], max_tokens: int, label_tokens: int = 0
) -> dict:
    body = {
        "model": "default",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    first = last = None
    completion = 0
    usage: dict = {}
    digest = hashlib.sha1()  # the streamed text: spec on must equal spec off
    pieces: list[str] = []
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            completion = int(
                (ev.get("usage") or {}).get("completion_tokens") or completion
            )
            for c in ev.get("choices") or []:
                delta = c.get("delta") or {}
                piece = (delta.get("reasoning_content") or "") + (
                    delta.get("content") or ""
                )
                pieces.append(piece)
                digest.update(piece.encode())
            if any(
                (c.get("delta") or {}).get("content")
                or (c.get("delta") or {}).get("reasoning_content")
                for c in ev.get("choices") or []
            ):
                last = time.monotonic()
                first = first or last
    if first is None or last is None or last <= first or completion < 2:
        raise RuntimeError(f"no decode timing ({completion} tokens)")
    if label_tokens:
        from prompt_len import check_served_length

        check_served_length(label_tokens, usage)
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "text_sha": digest.hexdigest()[:16],
        "text": "".join(pieces),
        "ttft_ms": round((first - t0) * 1000, 1),
        "completion_tokens": completion,
        "decode_tps": round((completion - 1) / (last - first), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument(
        "--mode", choices=("mtp", "dflash", "dmtp", "auto", "off"), required=True
    )
    ap.add_argument("--drafter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", default="prose,code")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument(
        "--words",
        type=int,
        default=0,
        help="prose prompt length in words (about 0.75 words per token); 0 = the 1K default",
    )
    ap.add_argument(
        "--label-tokens",
        type=int,
        default=0,
        help="the prompt length the run is labelled with: every stream fails unless the served usage.prompt_tokens is within 1% of it",
    )
    ap.add_argument(
        "--conc",
        type=int,
        default=1,
        help="streams in flight at once (rep rounds of this many)",
    )
    ap.add_argument("--port", type=int, default=18995)
    ap.add_argument("--tree")
    ap.add_argument(
        "--no-interposer",
        action="store_true",
        help="serve without the metalrt interposer: the decode tok/s of an unperturbed server (no GPU window columns)",
    )
    ap.add_argument(
        "--pin-nodes",
        type=int,
        default=None,
        help="with --full-chain: verify exactly this many drafts per round (0: the lane's plain step)",
    )
    ap.add_argument(
        "--moe-probe",
        action="store_true",
        help="log the distinct routed experts per verify forward (a counting run: the forward is serialised, tok/s is not a speed)",
    )
    ap.add_argument(
        "--draw-probe",
        action="store_true",
        help="log the HC-state and logits hash of every decoded position (one row; serialised, not a speed)",
    )
    ap.add_argument(
        "--full-chain",
        choices=("selector", "argmax"),
        help="pin the DFlash depth budget to the full chain; selector = the served chain readout, argmax = the head's bare argmax",
    )
    a = ap.parse_args()
    if a.mode == "dflash" and not a.drafter:
        print("--mode dflash needs --drafter DIR", file=sys.stderr)
        return 2
    here = Path(__file__).resolve()
    sys.path.insert(0, str(here.parent))
    sys.path.insert(0, str(here.parents[2] / "python"))
    import speed_vs_stock as svs

    from yunshu_verify import paths as host

    tree = str(Path(a.tree or here.parents[2]).resolve())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".server.log")
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=os.path.join(tree, "python"),
        DYLD_INSERT_LIBRARIES=str(host.METALRT / "libmetalrt_trace2.dylib"),
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_APC_DISK="0",
        YUNSHU_HOST="127.0.0.1",
        YUNSHU_CONSOLE="0",
    )
    env.pop("YUNSHU_DRAFT", None)
    if a.no_interposer:
        env.pop("DYLD_INSERT_LIBRARIES", None)
    if a.pin_nodes is not None:
        env["DECOMP_PIN_NODES"] = str(a.pin_nodes)
    if a.mode == "off":
        env["YUNSHU_DRAFT"] = "off"
    elif a.mode in ("mtp", "dmtp"):
        env["YUNSHU_DRAFT"] = a.mode
    elif a.mode == "dflash":
        env["YUNSHU_DRAFT"] = a.drafter
    port = free_port(a.port)
    log = open(log_path, "w")  # noqa: SIM115
    proc = subprocess.Popen(
        [
            sys.executable,
            *(
                ["-c", FULL_CHAIN_CODE, a.full_chain]
                if a.full_chain
                else ["-c", DRAW_PROBE_CODE, str(here.parent)]
                if a.draw_probe
                else ["-c", MOE_PROBE_CODE, str(here.parent)]
                if a.moe_probe
                else ["-m", "yunshu_cli"]
            ),
            "serve",
            "--model",
            a.model,
            "--port",
            str(port),
            "--no-console",
        ],
        cwd=tree,
        env=_hermetic.server_env(declared=env),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    result: dict = {
        "model": a.model,
        "mode": a.mode,
        "drafter": a.drafter,
        "tree": tree,
        "kinds": {},
    }
    try:
        for _ in range(1800):
            try:
                urllib.request.urlopen(url + "/v1/models", timeout=2)
                break
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"server exited rc={proc.returncode}: {log_path.read_text()[-500:]}"
                    ) from None
                time.sleep(1)
        else:
            raise RuntimeError("server not ready")
        for kind in a.kinds.split(","):
            streams = []
            mark = len(log_path.read_text(errors="replace"))
            for rep in range(a.reps):
                msgs = [
                    prompt_for(svs, kind, rep * a.conc + j, a.words)
                    for j in range(a.conc)
                ]
                with ThreadPoolExecutor(a.conc) as pool:
                    rows = list(
                        pool.map(
                            lambda m: stream_one(url, m, a.tokens, a.label_tokens),
                            msgs,
                        )
                    )
                print(kind, rep, rows, flush=True)
                if rep:  # the first round of a kind is a warm-up
                    streams.extend(rows)
            time.sleep(1.5)
            text = log_path.read_text(errors="replace")[mark:]
            parsed = parse_log(text)
            if not parsed["windows"] and not a.no_interposer:
                print(
                    "no GPU window line: interposer not loaded or no steady window",
                    file=sys.stderr,
                )
                return 1
            result["kinds"][kind] = {
                "streams": streams,
                **summarize(streams, parsed),
                "steps": parsed["steps"],
            }
    finally:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, 9)
        proc.wait(30)
        log.close()
    result["complete"] = True
    out.write_text(json.dumps(result, indent=1))
    print(
        json.dumps(
            {
                k: {x: v[x] for x in v if x != "streams"}
                for k, v in result["kinds"].items()
            },
            indent=1,
        )[:3000]
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
