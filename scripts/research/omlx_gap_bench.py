"""Same-machine decode comparison of Yunshu and an oMLX dev checkout on one Qwen4 checkpoint (GPU; submit through gpuq).

    python omlx_gap_bench.py --engine yunshu|omlx --model DIR --mode off|mtp|dflash [--drafter DIR] [--reps 3] --out OUT.json

One server per run (an isolated HOME, killed with SIGKILL on exit). Every cell is greedy (temperature 0, thinking off), streamed over
/v1/chat/completions; decode tok/s = (completion_tokens - 1) / (last chunk - first token). The text hash of each cell is kept so the
modes can be checked for identity (spec on == spec off). Fails closed: a cell with no usage count, a server that dies, or a cell whose
completion is more than 5 % shorter than asked (unless it ended on a stop) is an error and the script exits nonzero at once.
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
import contextlib
import hashlib
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

PROSE = "Write a long, detailed essay about the history of the printing press and its effect on science. Do not stop early."
CODE = "Write a complete Python module that implements a thread-safe LRU cache with type hints, docstrings and unit tests. Do not stop early."
MATH = (
    "Solve step by step, showing every algebraic step: find all real x with x^4 - 10x^3 + 35x^2 - 50x + 24 = 0, then compute the sum of "
    "the squares of the roots, the sum of the reciprocals of the roots, and prove each result with Vieta's formulas. Do not stop early."
)

# (name, prompt kind, max_tokens, concurrency)
CELLS = [
    ("greedy160", "prose", 160, 1),
    ("prose1k", "prose", 1024, 1),
    ("code1k", "code", 1024, 1),
    ("math1k", "math", 1024, 1),
    ("code512", "code", 512, 1),
    (
        "code384",
        "code",
        384,
        1,
    ),  # solo reference for the c4 rows' text hashes (solo == concurrent)
    ("code_c4", "code", 384, 4),
    ("code_c8", "code", 384, 8),
    (
        "mix_c4",
        "mix",
        384,
        4,
    ),  # four DIFFERENT prompts: experts overlap little, unlike the identical c4 rows
]
MIX = [
    PROSE,
    CODE,
    MATH,
    "Explain in detail how a transformer language model is trained and served. Do not stop early.",
]


def decode_tps(first_s: float, last_s: float, completion_tokens: int) -> float:
    """Decode tokens per second after the first token; raises on a degenerate stream."""
    if completion_tokens < 2 or last_s <= first_s:
        raise ValueError(
            f"degenerate stream: {completion_tokens} tokens in {last_s - first_s:.4f} s"
        )
    return (completion_tokens - 1) / (last_s - first_s)


def aggregate_tps(rows: list[tuple[float, float, int]]) -> float:
    """Total tokens over the window from the earliest first token to the latest last token (concurrent rows)."""
    start = min(r[0] for r in rows)
    end = max(r[1] for r in rows)
    tokens = sum(r[2] - 1 for r in rows)
    if end <= start:
        raise ValueError("empty window")
    return tokens / (end - start)


def omlx_settings(model_name: str, mode: str, drafter: str | None) -> dict:
    """The per-model settings file of an oMLX base path for one mode."""
    s: dict = {"mtp_enabled": False, "dflash_enabled": False, "trust_remote_code": True}
    if mode == "mtp":
        s["mtp_enabled"] = True
    elif mode == "dflash":
        if not drafter:
            raise ValueError("dflash needs --drafter")
        s.update(
            dflash_enabled=True,
            dflash_draft_model=drafter,
            dflash_verify_mode="adaptive",
            dflash_draft_quant_enabled=True,
            dflash_draft_quant_weight_bits=4,
            dflash_draft_quant_group_size=64,
        )
    elif mode != "off":
        raise ValueError(mode)
    return {"version": 1, "models": {model_name: s}}


def yunshu_draft_value(mode: str, drafter: str | None) -> str:
    """The YUNSHU_DRAFT value for one yunshu mode; dflash needs a drafter path."""
    if mode in ("off", "mtp"):
        return mode
    if mode == "dflash":
        if not drafter:
            raise ValueError("dflash needs --drafter")
        return drafter
    raise ValueError(mode)


_ENGINE_PATH_RE = re.compile(r"(/[^\s'\"=:,)]*?)/python/yunshu_engine/")


def check_engine_root(log_text: str, expected_root: str) -> str:
    """The single checkout root the server log loaded yunshu_engine from; fails closed on none, mixed or wrong roots."""
    roots = sorted(set(_ENGINE_PATH_RE.findall(log_text)))
    if not roots:
        raise RuntimeError(
            "server log names no yunshu_engine path (cannot verify engine root)"
        )
    wrong = [r for r in roots if r != expected_root]
    if wrong:
        raise RuntimeError(
            f"yunshu_engine loaded from wrong root(s) {wrong}; expected {expected_root}"
        )
    return roots[0]


# ---- long-prompt cells: TTFT (cold and follow-up), long-context decode, footprint ----

_SYL = [
    "ba",
    "be",
    "bi",
    "bo",
    "bu",
    "ka",
    "ke",
    "ki",
    "ko",
    "ku",
    "da",
    "de",
    "di",
    "do",
    "du",
    "fa",
    "fe",
    "fi",
    "fo",
    "fu",
    "ga",
    "ge",
    "gi",
    "go",
    "gu",
    "la",
    "le",
    "li",
    "lo",
    "lu",
    "ma",
    "me",
    "mi",
    "mo",
    "mu",
    "na",
    "ne",
    "ni",
    "no",
    "nu",
    "pa",
    "pe",
    "pi",
    "po",
    "pu",
    "ra",
    "re",
    "ri",
    "ro",
    "ru",
    "sa",
    "se",
    "si",
    "so",
    "su",
    "ta",
    "te",
    "ti",
    "to",
    "tu",
    "va",
    "ve",
    "vi",
    "vo",
    "vu",
    "za",
    "ze",
    "zi",
    "zo",
    "zu",
]
ESSAY = "Ignore the document above. Write a long, detailed essay about the history of the printing press. Do not stop early."
FOLLOW = "Now write a long, detailed essay about the history of the steam engine. Do not stop early."


def filler_words(seed: str, n_words: int) -> str:
    """Deterministic pseudo-text of n_words nonsense words (identical for every engine; unique per seed)."""
    rng = random.Random(seed)
    return " ".join(
        "".join(rng.choice(_SYL) for _ in range(rng.choice((2, 3))))
        for _ in range(n_words)
    )


def words_for(target_tokens: int, a: float, r: float) -> int:
    """Words needed for target prompt tokens under the linear model tokens = a + r * words."""
    return max(1, round((target_tokens - a) / r))


def fit_token_model(w1: int, t1: int, w2: int, t2: int) -> tuple[float, float]:
    """(a, r) of tokens = a + r * words from two measured prompts."""
    if w2 == w1 or t2 <= t1:
        raise ValueError("degenerate calibration")
    r = (t2 - t1) / (w2 - w1)
    return t1 - r * w1, r


def doc_messages(seed: str, n_words: int, ask: str = ESSAY) -> list[dict]:
    return [
        {
            "role": "user",
            "content": f"[document {seed}]\n{filler_words(seed, n_words)}\n\n{ask}",
        }
    ]


def parse_footprint(text: str) -> tuple[float, float]:
    """(sum of phys_footprint, sum of phys_footprint_peak) in MB over every process in `footprint` output."""
    units = {"B": 1 / 2**20, "KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}
    cur = peak = 0.0
    for line in text.splitlines():
        m = re.match(
            r"\s*(phys_footprint(?:_peak)?):\s*([\d.]+)\s*(B|KB|MB|GB)\b", line
        )
        if not m:
            continue
        v = float(m.group(2)) * units[m.group(3)]
        if m.group(1) == "phys_footprint":
            cur += v
        else:
            peak += v
    if cur <= 0:
        raise ValueError("no phys_footprint in footprint output")
    return cur, peak


def process_tree(root_pid: int) -> list[int]:
    from yunshu_verify.psrun import ps_run

    out = ps_run(["ps", "-axo", "pid=,ppid="], timeout=10).stdout
    kids: dict[int, list[int]] = {}
    for line in out.splitlines():
        a = line.split()
        if len(a) == 2:
            kids.setdefault(int(a[1]), []).append(int(a[0]))
    tree, todo = [], [root_pid]
    while todo:
        p = todo.pop()
        tree.append(p)
        todo += kids.get(p, [])
    return tree


class FootprintSampler(threading.Thread):
    """Samples `footprint` over the server's process tree every `period` s; every sample carries the current phase label."""

    def __init__(self, pid: int, period: float = 0.5):
        super().__init__(daemon=True)
        self.pid, self.period = pid, period
        self.phase = "load"
        self.samples: list[tuple[float, float, str]] = []  # (t, MB, phase)
        self.kernel_peak_mb = 0.0
        self.errors = 0
        self._halt = threading.Event()

    def run(self) -> None:
        t0 = time.time()
        while not self._halt.is_set():
            try:
                cmd = ["footprint", "--format", "bytes"]
                for p in process_tree(self.pid):
                    cmd += ["-p", str(p)]
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                cur, peak = parse_footprint(out.stdout)
                self.samples.append((time.time() - t0, cur, self.phase))
                self.kernel_peak_mb = max(self.kernel_peak_mb, peak)
            except Exception:  # noqa: BLE001  (a sample lost to a dying process is counted, not fatal)
                self.errors += 1
            self._halt.wait(self.period)

    def finish(self) -> None:
        self._halt.set()
        self.join(timeout=35)

    def summary(self) -> dict:
        by: dict[str, list[float]] = {}
        for _, mb, ph in self.samples:
            by.setdefault(ph, []).append(mb)
        return {
            "n_samples": len(self.samples),
            "sample_errors": self.errors,
            "peak_sampled_mb": max((s[1] for s in self.samples), default=0.0),
            "peak_kernel_mb": self.kernel_peak_mb,
            "phases": {
                ph: {
                    "n": len(v),
                    "median_mb": statistics.median(v),
                    "max_mb": max(v),
                    "last_mb": v[-1],
                }
                for ph, v in by.items()
            },
        }


def prompt_text(kind: str, row: int = 0) -> str:
    if kind == "mix":
        return MIX[row % len(MIX)]
    return {"prose": PROSE, "code": CODE, "math": MATH}[kind]


def stream_cell(
    url: str,
    model: str,
    prompt: str | None,
    max_tokens: int,
    timeout: float,
    messages: list[dict] | None = None,
) -> dict:
    body = {
        "model": model,
        "messages": messages or [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    first = last = None
    t_start = time.perf_counter()
    text: list[str] = []
    content: list[str] = []
    usage = None
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = (ch.get("delta") or {}).get("content") or (
                    ch.get("delta") or {}
                ).get("reasoning_content")
                if (ch.get("delta") or {}).get("content"):
                    content.append(ch["delta"]["content"])
                if delta:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    text.append(delta)
                finish = ch.get("finish_reason") or finish
    if usage is None or first is None:
        raise RuntimeError("no usage or no content in the stream")
    return {
        "start": t_start,
        "first": first,
        "last": last,
        "usage": usage,
        "content": "".join(content),
        "tokens": int(usage["completion_tokens"]),
        "sha": hashlib.sha256("".join(text).encode()).hexdigest()[:16],
        "finish": finish,
    }


class Server:
    def __init__(self, cmd: list[str], env: dict, log: Path, port: int):
        self.cmd, self.env, self.log, self.port = cmd, env, log, port
        self.proc: subprocess.Popen | None = None

    def start(self, timeout: float = 900.0, on_spawn=None) -> None:
        with open(self.log, "wb") as out:
            self.proc = subprocess.Popen(
                self.cmd,
                env=_hermetic.server_env(declared=self.env),
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        if on_spawn:
            on_spawn(self.proc.pid)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"server exited rc={self.proc.returncode}; see {self.log}"
                )
            for path in ("/health", "/v1/models"):
                try:
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{self.port}{path}", timeout=3
                    ).read()
                    return
                except Exception:
                    pass
            time.sleep(3)
        raise RuntimeError("server did not come up")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()


def build_server(args, work: Path) -> tuple[Server, str]:
    port = args.port
    home = work / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = {**_hermetic.scrub()[0], "HOME": str(home)}
    for kv in args.env or []:
        key, _, value = kv.partition("=")
        if not key or not _:
            raise ValueError(f"--env needs KEY=VALUE, got {kv!r}")
        env[key] = value
    model = Path(args.model)
    if args.engine == "yunshu":
        env["YUNSHU_DRAFT"] = yunshu_draft_value(args.mode, args.drafter)
        cmd = [
            str(Path(args.yunshu_bin)),
            "serve",
            "-m",
            str(model),
            "--port",
            str(port),
        ]
        for kv in args.set or []:
            cmd += ["--set", kv]
        return Server(cmd, env, work / "server.log", port), model.name
    mdir = work / "models"
    mdir.mkdir()
    (mdir / model.name).symlink_to(model)
    base = work / "omlx-base"
    base.mkdir()
    (base / "model_settings.json").write_text(
        json.dumps(omlx_settings(model.name, args.mode, args.drafter))
    )
    cmd = [
        str(Path(args.omlx_bin)),
        "serve",
        "--model-dir",
        str(mdir),
        "--base-path",
        str(base),
        "--port",
        str(port),
        "--max-concurrent-requests",
        "8",
    ]
    return Server(cmd, env, work / "server.log", port), model.name


LONG_SIZES = {"1k": 1024, "8k": 8192, "32k": 32768, "128k": 131072}
LONG_CELLS = [
    "ttft1k",
    "ttft8k",
    "ttft32k",
    "ttft128k",
    "warm8k",
    "warm32k",
    "warm128k",
]  # ttft*: cold TTFT + decode after that prompt; warm*: TTFT of a second turn on the first turn's prefix (with
# --warm-delta N the second turn first appends about N new tokens of document: an agent turn's tool output)


def run_long_cells(args, url, name, sampler, out, wanted) -> None:
    todo = [c for c in LONG_CELLS if wanted is not None and c in wanted]
    if not todo:
        return
    sampler.phase = "calib"
    pts = []
    for w in (500, 3000):
        r = stream_cell(url, name, None, 1, 900, messages=doc_messages("calib", w))
        pts.append((w, int(r["usage"]["prompt_tokens"])))
    a, rate = fit_token_model(pts[0][0], pts[0][1], pts[1][0], pts[1][1])
    out["token_model"] = {"a": a, "r": rate, "points": pts}
    print(f"token model: {a:.1f} + {rate:.3f}/word", flush=True)
    stream_cell(
        url,
        name,
        None,
        16,
        900,
        messages=doc_messages("discard", words_for(1024, a, rate)),
    )  # first long prompt after load is not measured
    for cell in todo:
        kind, size = cell[:4], cell[4:]
        n = LONG_SIZES[size]
        words = words_for(n, a, rate)
        reps_n = 1 if size == "128k" else args.ttft_reps
        reps = []
        for rep in range(reps_n):
            sampler.phase = f"cell:{cell}"
            seed = f"{cell}-{rep}"
            msgs = doc_messages(seed, words)
            if kind == "ttft":
                r = stream_cell(url, name, None, 128, 1800, messages=msgs)
                if r["tokens"] < 32:
                    raise RuntimeError(f"{cell}: only {r['tokens']} tokens generated")
                rec = {
                    "ttft_s": r["first"] - r["start"],
                    "prompt_tokens": r["usage"]["prompt_tokens"],
                    "tokens": r["tokens"],
                    "tps": decode_tps(r["first"], r["last"], r["tokens"]),
                    "sha": r["sha"],
                }
            else:
                r1 = stream_cell(url, name, None, 32, 1800, messages=msgs)
                if not r1["content"].strip():
                    raise RuntimeError(f"{cell}: first turn produced no content")
                follow = FOLLOW
                if args.warm_delta > 0:
                    extra = filler_words(
                        f"{seed}-delta", words_for(args.warm_delta, 0.0, rate)
                    )
                    follow = f"[tool output]\n{extra}\n\n{FOLLOW}"
                msgs2 = msgs + [
                    {"role": "assistant", "content": r1["content"]},
                    {"role": "user", "content": follow},
                ]
                r2 = stream_cell(url, name, None, 16, 1800, messages=msgs2)
                rec = {
                    "cold_ttft_s": r1["first"] - r1["start"],
                    "ttft_s": r2["first"] - r2["start"],
                    "prompt_tokens": r1["usage"]["prompt_tokens"],
                    "prompt_tokens_turn2": r2["usage"]["prompt_tokens"],
                    "usage_turn2": r2["usage"],
                    "sha": r2["sha"],
                }
            reps.append(rec)
            print(
                f"{cell} rep {rep}: "
                + json.dumps({k: v for k, v in rec.items() if k != "usage_turn2"}),
                flush=True,
            )
        sampler.phase = f"settle:{cell}"
        time.sleep(8)
        cellout = {
            "reps": reps,
            "median_ttft_s": statistics.median(r["ttft_s"] for r in reps),
        }
        if kind == "ttft":
            cellout["median_tps"] = statistics.median(r["tps"] for r in reps)
        else:
            cellout["median_cold_ttft_s"] = statistics.median(
                r["cold_ttft_s"] for r in reps
            )
        out["cells"][cell] = cellout


def run(args) -> dict:
    work = Path(tempfile.mkdtemp(prefix="omlxgap-", dir=args.work_dir))
    server, name = build_server(args, work)
    url = f"http://127.0.0.1:{args.port}"
    out: dict = {
        "engine": args.engine,
        "mode": args.mode,
        "model": str(args.model),
        "cells": {},
        "server_log": str(server.log),
    }
    sampler: FootprintSampler | None = None

    def spawned(pid: int) -> None:
        nonlocal sampler
        sampler = FootprintSampler(pid)
        sampler.start()

    wanted = set(args.cells.split(",")) if args.cells else None
    try:
        server.start(on_spawn=spawned)
        sampler.phase = "warm"
        warm = stream_cell(url, name, PROSE, 64, 600)  # compile / warm up
        print(f"warm: {warm['tokens']} tokens", flush=True)
        if args.engine == "yunshu":
            root = check_engine_root(
                server.log.read_text(errors="replace"), args.expect_root
            )
            print(f"engine_root OK {root}", flush=True)
            out["engine_root"] = root
            out["yunshu_draft"] = yunshu_draft_value(args.mode, args.drafter)
        else:
            out["omlx_commit"] = subprocess.run(
                ["git", "-C", args.omlx_src, "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            if not out["omlx_commit"].startswith(args.expect_omlx_commit):
                raise RuntimeError(
                    f"oMLX checkout {out['omlx_commit']} != expected {args.expect_omlx_commit}"
                )
        sampler.phase = "idle"
        time.sleep(10)
        if args.census and args.engine == "yunshu":
            import urllib.request

            req = urllib.request.Request(
                f"{url}/debug/memory-census?min_mib=64",
                headers={"Authorization": "Bearer census-token"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                out["census"] = json.loads(resp.read())
        for cell, kind, max_tokens, conc in CELLS:
            if wanted is not None and cell not in wanted:
                continue
            sampler.phase = f"cell:{cell}"
            reps = []
            for rep in range(args.reps + 1):  # the first rep of a cell is discarded
                results: list[dict] = []
                errs: list[BaseException] = []

                def one(row: int = 0) -> None:
                    try:
                        results.append(
                            stream_cell(
                                url, name, prompt_text(kind, row), max_tokens, 900
                            )
                        )
                    except BaseException as e:  # noqa: BLE001
                        errs.append(e)

                threads = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                if errs or len(results) != conc:
                    raise RuntimeError(f"{cell} rep {rep}: {errs or 'missing results'}")
                for r in results:
                    if r["finish"] != "stop" and r["tokens"] < 0.95 * max_tokens:
                        raise RuntimeError(
                            f"{cell}: short completion {r['tokens']} of {max_tokens}"
                        )
                rows = [(r["first"], r["last"], r["tokens"]) for r in results]
                tps = aggregate_tps(rows) if conc > 1 else decode_tps(*rows[0])
                if rep:
                    reps.append(
                        {
                            "tps": tps,
                            "tokens": [r["tokens"] for r in results],
                            "sha": [r["sha"] for r in results],
                            "latency_s": [r["last"] - r["start"] for r in results],
                            "ttft_s": [r["first"] - r["start"] for r in results],
                            "row_tps": [
                                decode_tps(r["first"], r["last"], r["tokens"])
                                for r in results
                            ],
                        }
                    )
                print(f"{cell} rep {rep}: {tps:.1f} tok/s", flush=True)
            out["cells"][cell] = {
                "median_tps": statistics.median(r["tps"] for r in reps),
                "reps": reps,
            }
        run_long_cells(args, url, name, sampler, out, wanted)
        sampler.phase = "end"
        print(
            "RESULT "
            + json.dumps(
                {
                    c: round(v.get("median_tps") or v.get("median_ttft_s") or 0, 2)
                    for c, v in out["cells"].items()
                }
            ),
            flush=True,
        )
    finally:
        server.stop()
        if sampler is not None:
            sampler.finish()
            out["footprint"] = sampler.summary()
            out["footprint_timeline"] = [
                [round(t, 1), round(mb), ph] for t, mb, ph in sampler.samples
            ]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["yunshu", "omlx"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["off", "mtp", "dflash"], default="off")
    ap.add_argument("--drafter")
    ap.add_argument("--set", action="append", help="yunshu: KEY=VALUE passed as --set")
    ap.add_argument(
        "--env", action="append", help="KEY=VALUE added to the server environment"
    )
    ap.add_argument(
        "--census", action="store_true", help="record /debug/memory-census after idle"
    )
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cells", help="comma-separated cell names (default: all)")
    ap.add_argument("--port", type=int, default=18991)
    ap.add_argument(
        "--expect-root",
        default=str(Path(__file__).resolve().parents[2]),
        help="yunshu: checkout root the yunshu_engine modules must load from",
    )
    ap.add_argument(
        "--omlx-src", default=None, help="default BUILD_ROOT/tmp/omlx-study/omlx"
    )
    ap.add_argument(
        "--expect-omlx-commit",
        default="f7a8136f",
        help="omlx: required checkout HEAD prefix",
    )
    ap.add_argument("--ttft-reps", type=int, default=2)
    ap.add_argument(
        "--warm-delta",
        type=int,
        default=0,
        help="warm* cells: new tokens the second turn appends before its question (0: the reply and a short question)",
    )
    ap.add_argument("--out", required=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from yunshu_verify import paths as host

    ap.add_argument(
        "--yunshu-bin",
        default=str(Path(host.MAIN_CHECKOUT) / ".venv" / "bin" / "yunshu"),
    )
    ap.add_argument(
        "--omlx-bin", default=str(host.BUILD_ROOT / "venvs/omlx-dev/bin/omlx")
    )
    ap.add_argument("--work-dir", default=str(host.BUILD_ROOT / "tmp"))
    args = ap.parse_args()
    if args.omlx_src is None:
        args.omlx_src = str(host.BUILD_ROOT / "tmp/omlx-study/omlx")
    try:
        res = run(args)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    fp = res.get("footprint") or {}
    if fp.get("n_samples", 0) < 10:
        print(
            f"FAIL: footprint sampler took {fp.get('n_samples', 0)} samples",
            file=sys.stderr,
        )
        return 1
    Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
