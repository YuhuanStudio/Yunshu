"""SPEC-65 Stage A probe: what a streaming row feels while a newcomer's prefill runs beside it.

One server (the tree the job runs from, port never :8000, a fresh APC scratch dir per run —
SPEC-64's lesson), then per case a newcomer arrives while row B streams a long reply:

  a) tail    — request A (a ~192K-token document, max_tokens 1) writes its checkpoint; then B
               starts; once B has --lead tokens, A2 = A + a ~2K-token analysis section arrives:
               its prefix hit restores and its TAIL prefills beside B. This is READY-58c's
               beside-decode2 scenario (premise: the 1792-token tail ran as ONE fn_span of
               ~400 ms and the streaming row's gap was ~740 ms).
  b) cold32  — a cold ~32K-token prompt (unique text: no APC hit by construction).
  c) cold128 — a cold ~128K-token prompt.

Recorded per case: B's inter-token gaps inside [newcomer send, newcomer first token]
(max, p99, sum of gaps > 100 ms, count, the outside-window median as baseline) with the worst
gap's wall clock for log alignment, the newcomer's TTFT, and every prefill span the serve log
attributes to the newcomer (span range, len, cut, submit/wait ms, timestamp). Fail-closed:
case a must show the engagement (cached_tokens > 0, a turn-stage hit, or a first span that
starts past 0), B's reply must be non-empty, and the newcomer's spans must be found.

    python s65_span_beside_decode.py --out DIR --cases a,b,c [--smoke] [--port 18991]

Outputs: DIR/s65-span.jsonl (one line per case, fail-closed per case), DIR/s65-span.json
(summary), DIR/serve-s65.log. Run through gpuq; the server is killed on every exit. No paid
keys (web search providers disabled).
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
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

MODEL_DIR = str(host.MODELS_PRIMARY / "mlx-community" / "Qwen4-35B-A3B-oQ4e-mtp")

# the same deterministic CJK+code agent-session corpus as SPEC-64's gate (~268 tokens/segment)
BASE = (
    "云起数推理引擎在 Apple Silicon 上以 MLX 栈运行，支持工具调用、JSON schema 约束解码与推测解码。"
    "The round driver batches concurrent rows: every request is a row that prefills on its own "
    "cache and joins a shared decode batch with slot buffers, per-row sampling and an APC prefix "
    "cache for every family whose cache components clone and restore exactly. "
    "def draft_vocab_probe(n_ids: int, high_frac: float) -> list[int]:\n"
    "    rows = []\n"
    "    for i in range(n_ids):\n"
    "        if i % 10 < int(high_frac * 10):\n"
    "            rows.append(65536 + (i * 7919) % 182784)\n"
    "        else:\n"
    "            rows.append(i % 65536)\n"
    "    return sorted(set(rows))\n"
    "生产环境的停顿报告记录了 mlx-global 线程在同一段栈上停留超过两秒的情况：APC SSD 恢复、"
    "draft_vocab.set_context 的 admission eval，以及 _republish_reference 的 K/V 清零。"
    "Measurement never spends paid API credits: the web search providers stay disabled and the "
    "harness records a paid-zero canary before and after every run.\n"
)

B_PROMPT = (
    "请写一份至少 3000 字的完整技术分析，主题：「单机 LLM 推理引擎的调度设计」。"
    "必须包含至少 15 个小节，每节至少 200 字，涵盖 prefill、decode、batching、KV cache、"
    "prefix caching、speculative decoding、并发、内存管理、量化、kernel、调度策略、吞吐、"
    "延迟、TTFT、ITL，结尾附术语表。逐节完整写出，不要省略。\n"
)

SCALES = {
    "full": {
        "tokens_a": 192_000,
        # the tail over the cached prefix is the spec's ~2K: A's checkpoints land on the 2048
        # grid (hit 190464), so +500 tokens of continuation gives a ~2058-token tail — the
        # premise's shape (1792 span + 63 tail), not 3.5K
        "a2_extra": 500,
        "cold32": 32_000,
        "cold128": 128_000,
        "lead": 32,
        # B must still be streaming through the whole window: a long-form task (the step0 run's
        # B answered its explanation prompt in 592 tokens and finished before the newcomer
        # arrived — the window measured nothing) and a cap that outlasts every case's prefill
        "b_max_tokens": 1500,
        "a2_max_tokens": 64,
        "cold_max_tokens": 8,
    },
    "smoke": {
        "tokens_a": 16_000,
        "a2_extra": 200,
        "cold32": 4_000,
        "cold128": 8_000,
        "lead": 8,
        "b_max_tokens": 200,
        "a2_max_tokens": 16,
        "cold_max_tokens": 4,
    },
}


def _tokenizer():
    """The served tokenizer without remote code: the engine's own path (SPEC-64's probe)."""
    from mlx_lm.utils import load_tokenizer

    from yunshu_engine.arch.qwen4.tokenizer_compat import ensure_tokenizer_dir

    return load_tokenizer(Path(ensure_tokenizer_dir(MODEL_DIR)))


def n_ids(tok, text: str) -> int:
    res = tok.encode(text)
    if hasattr(res, "ids"):
        return len(res.ids)
    return len(res)


def make_doc(tok, marker: str, target: int) -> tuple[str, int]:
    """Deterministic text of (approximately, then exactly) ``target`` tokens: whole segments of
    the corpus, then a character-level binary search. Unique per marker so cold prompts never
    hit another case's cache."""

    def build(segs: int) -> str:
        return "".join(f"[{marker} seg {s}] " + BASE for s in range(segs))

    segs = max(2, target // 260 + 2)
    text = build(segs)
    n = n_ids(tok, text)
    while n < target:
        segs += 1
        text = build(segs)
        n = n_ids(tok, text)
    while n - 300 > target:
        segs -= 1
        text = build(segs)
        n = n_ids(tok, text)
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if n_ids(tok, text[:mid]) <= target:
            lo = mid
        else:
            hi = mid - 1
    cut = text[:lo]
    return cut, n_ids(tok, cut)


def _post(port: int, body: dict, timeout: int = 3600):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def stream_chat(
    port: int,
    model: str,
    messages: list,
    max_tokens: int,
    include_usage: bool = True,
    stamps_out: list | None = None,
):
    """Streamed greedy chat. Returns (stamps, text, usage); stamps are (wall, mono) per delta
    that carried content or reasoning. usage is None when the gateway sent none. With
    ``stamps_out``, every stamp is appended to that list AS IT ARRIVES (the concurrent case
    reads it while the stream is live — the step0 run measured an empty window because B's
    stamps only landed when B finished)."""
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    if include_usage:
        body["stream_options"] = {"include_usage": True}
    stamps: list[tuple[float, float]] = stamps_out if stamps_out is not None else []
    parts: list[str] = []
    usage = None
    with _post(port, body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    stamps.append((time.time(), time.perf_counter()))
                    parts.append(piece)
    return stamps, "".join(parts), usage


def gaps_in(stamps: list[tuple[float, float]], t_from: float, t_to: float) -> dict:
    """Inter-token gaps (ms) whose closing token arrived in [t_from, t_to] (mono clock), plus
    the outside-window median (B's baseline jitter), the worst gap's wall clock, and the
    longest SILENCE of B inside the window ("max_silence_ms": the longest inter-token interval
    overlapping [t_from, t_to]). A freeze longer than the window produces no qualifying
    closing stamps at all — the step0b run's B was silent 4.4 s inside a 5.7 s window while
    the closing-stamp gaps showed only 7 small cadences — so the silence metric is the honest
    freeze measurement."""
    pairs = list(zip(stamps, stamps[1:], strict=False))
    inside = [b - a for (_, a), (_, b) in pairs if t_from <= b <= t_to]
    outside = [b - a for (_, a), (_, b) in pairs if b < t_from]
    ordered = sorted(inside)
    silences = [
        min(b, t_to) - max(a, t_from)
        for (_, a), (_, b) in pairs
        if min(b, t_to) > max(a, t_from)
    ]

    def q(sorted_list, p):
        return (
            round(
                sorted_list[min(len(sorted_list) - 1, int(p * len(sorted_list)))]
                * 1000,
                1,
            )
            if sorted_list
            else 0.0
        )

    worst = max(
        ((b - a, a, b) for (_, a), (_, b) in pairs if t_from <= b <= t_to), default=None
    )
    clock = time.time() - time.perf_counter()
    return {
        "max_ms": round(ordered[-1] * 1000, 1) if ordered else 0.0,
        "p99_ms": q(ordered, 0.99),
        "sum_over_100ms": round(sum(g for g in inside if g > 0.1) * 1000, 1),
        "n_gaps": len(inside),
        "max_silence_ms": round(max(silences) * 1000, 1) if silences else 0.0,
        "window_width_ms": round((t_to - t_from) * 1000, 1),
        "outside_median_ms": q(sorted(outside), 0.5),
        "worst_gap_wall": [round(worst[1] + clock, 3), round(worst[2] + clock, 3)]
        if worst
        else None,
    }


_TS_RE = re.compile(r"(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+")
_WINDOW_KINDS = (
    ("stall", "stall: thread"),
    ("handoff_wait", "pending SSD handoffs"),
    ("ckpt_store", "on the driver thread"),
    ("lookup_phases", "APC lookup phases"),
    ("write_behind", "write-behind: file written"),
    ("admission", "Memory admission:"),
    ("turn_stages", "turn stages:"),
    ("apc_store", "APC store:"),
    ("apc_disk", "APC disk:"),
    ("evicted", "APC: evicted"),
    ("prefetch", "APC prefetch"),
)


def parse_window_log(log_text: str, t_from: float, t_to: float) -> list[dict]:
    """The serve log's interesting lines inside the case window, each with its offset from
    the newcomer's send time — the decomposition of what B waited behind."""
    out = []
    for line in log_text.splitlines():
        m = _TS_RE.match(line)
        if not m:
            continue
        try:
            ts = time.mktime(time.strptime(m["ts"], "%Y-%m-%d %H:%M:%S"))
        except ValueError:
            continue
        if not (t_from - 1 <= ts <= t_to + 1):
            continue
        kind = next((k for k, needle in _WINDOW_KINDS if needle in line), None)
        if kind is None:
            continue
        out.append(
            {
                "t": round(ts - t_from, 3),
                "kind": kind,
                "text": line.split(" INFO ", 1)[-1].split(" WARNING ", 1)[-1][:200],
            }
        )
    return out


SPAN_RE = re.compile(
    r"(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+.*fn_span path=\S+ ids=(?P<ids>\d+) "
    r"span=(?P<a>\d+):(?P<b>\d+) len=(?P<len>\d+) cut=(?P<cut>\S+) "
    r"submit=(?P<submit>[\d.]+) wait=(?P<wait>[\d.]+)"
)
HIT_RE = re.compile(r"turn stages: ids=(?P<ids>\d+) hit=(?P<hit>\d+)")


def parse_spans(
    log_text: str, ids: int, t_wall_from: float, t_wall_to: float, tol: int = 40
) -> list[dict]:
    """The serve log's fn_span lines for one request: prompt id count within ±tol of the
    client's expectation (the server applies the chat template) inside the case's window."""
    out = []
    for m in SPAN_RE.finditer(log_text):
        if abs(int(m["ids"]) - ids) > tol:
            continue
        ts = time.mktime(time.strptime(m["ts"], "%Y-%m-%d %H:%M:%S"))
        if not (t_wall_from - 3 <= ts <= t_wall_to + 3):
            continue
        out.append(
            {
                "ids": int(m["ids"]),
                "span": f"{m['a']}:{m['b']}",
                "len": int(m["len"]),
                "cut": m["cut"],
                "submit_ms": float(m["submit"]),
                "wait_ms": float(m["wait"]),
                "ts": round(ts, 3),
            }
        )
    return out


def parse_hit(log_text: str, ids: int, t_wall_from: float, tol: int = 40) -> int | None:
    for m in HIT_RE.finditer(log_text):
        if abs(int(m["ids"]) - ids) <= tol:
            return int(m["hit"])
    return None


def run_case(
    case: str, model: str, tok, scale: dict, port: int, srv_log: Path
) -> dict | None:
    """One case. Returns the record, or None with a printed reason (fail closed)."""
    t_start = time.time()
    newcomer_text = ""

    if case == "a":
        # A first (before B): the document's checkpoint must exist for A2's prefix hit
        a_text, a_n = make_doc(tok, "s65-a", scale["tokens_a"])
        with _post(
            port,
            {
                "model": model,
                "messages": [{"role": "user", "content": a_text}],
                "max_tokens": 1,
                "temperature": 0,
            },
        ) as r:
            a_usage = json.load(r).get("usage", {})
        extra, extra_n = make_doc(tok, "s65-a2x", scale["a2_extra"])
        newcomer_text = a_text + "\n" + extra
        newcomer_ids = n_ids(tok, newcomer_text)
        max_tokens = scale["a2_max_tokens"]
        print(
            f"case a: A={a_usage.get('prompt_tokens')} prompt tokens (local {a_n}), "
            f"A2 local {newcomer_ids} (+{extra_n})",
            flush=True,
        )
    else:
        size_key = "cold32" if case == "b" else "cold128"
        newcomer_text, newcomer_ids = make_doc(tok, f"s65-{size_key}", scale[size_key])
        max_tokens = scale["cold_max_tokens"]

    # row B streams beside everything that follows. Its stamps land in the shared list AS they
    # arrive: the lead loop must see B mid-stream, and the gap window is B's live stamps
    # (the step0 run wrote B's stamps only at completion — the newcomer arrived after B had
    # finished and the window measured nothing).
    b_stamps: list[tuple[float, float]] = []
    b_state = {"text": "", "usage": None, "error": None}

    def stream_b():
        try:
            _, tx, us = stream_chat(
                port,
                model,
                [{"role": "user", "content": B_PROMPT}],
                scale["b_max_tokens"],
                stamps_out=b_stamps,
            )
            b_state.update(text=tx, usage=us)
        except Exception as exc:  # noqa: BLE001 — the lead loop reports it
            b_state["error"] = repr(exc)

    b_thread = threading.Thread(target=stream_b, daemon=True)
    b_thread.start()
    deadline = time.time() + 600
    while len(b_stamps) < scale["lead"]:
        if time.time() > deadline or (not b_thread.is_alive() and not b_stamps):
            print(
                f"case {case}: B never reached the lead tokens ({len(b_stamps)} "
                f"< {scale['lead']}), error={b_state['error']}",
                flush=True,
            )
            return None
        time.sleep(0.2)

    # the newcomer arrives; B keeps streaming
    t_send_wall = time.time()
    t_send_mono = time.perf_counter()
    try:
        stamps, text, usage = stream_chat(
            port, model, [{"role": "user", "content": newcomer_text}], max_tokens
        )
    except Exception as exc:  # noqa: BLE001
        print(f"case {case}: newcomer request failed: {exc!r}", flush=True)
        return None
    first_mono = stamps[0][1] if stamps else None
    if first_mono is None:
        print(f"case {case}: newcomer streamed no tokens", flush=True)
        return None
    ttft_ms = round((first_mono - t_send_mono) * 1000, 1)

    # the window must actually contain B streaming: fewer than 2 of its tokens inside means B
    # finished or stalled before the newcomer's first token (the gap stats would be empty —
    # fail closed rather than report a measurement of nothing)
    in_window = [s for (_, s) in b_stamps if t_send_mono <= s <= first_mono]
    if len(in_window) < 2:
        print(
            f"case {case}: B had only {len(in_window)} token(s) inside the window "
            f"({(first_mono - t_send_mono) * 1000:.0f} ms wide) — fail closed",
            flush=True,
        )
        return None

    b_thread.join(timeout=900)
    if not b_state["text"]:
        print(
            f"case {case}: B's reply is empty (error={b_state['error']}) — fail closed",
            flush=True,
        )
        return None

    log_text = srv_log.read_text(errors="replace")
    spans = parse_spans(log_text, newcomer_ids, t_send_wall, time.time())
    if not spans:
        print(
            f"case {case}: no fn_span lines within ±40 ids of {newcomer_ids} in the window "
            f"— fail closed",
            flush=True,
        )
        return None

    # the window [send, newcomer's first token] holds only the newcomer's prefill freeze;
    # stamps past it are B+newcomer decode sharing, which gaps_in excludes by construction
    gaps = gaps_in(b_stamps, t_send_mono, first_mono)

    cached = None
    if usage:
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    hit = parse_hit(log_text, newcomer_ids, t_send_wall)
    first_span_start = int(spans[0]["span"].split(":")[0])
    engaged = bool(
        (cached or 0) > 0 or (hit or 0) > 0 or (case == "a" and first_span_start > 0)
    )
    if case == "a" and not engaged:
        print(
            f"case a: no engagement evidence (cached={cached}, hit={hit}, "
            f"first_span_start={first_span_start}) — fail closed",
            flush=True,
        )
        return None

    return {
        "case": case,
        "newcomer_prompt_tokens_local": newcomer_ids,
        "newcomer_prompt_tokens_server": (usage or {}).get("prompt_tokens"),
        "newcomer_ttft_ms": ttft_ms,
        "newcomer_cached_tokens": cached,
        "newcomer_hit_tokens": hit,
        "b_gaps": gaps,
        "b_tokens_total": len(b_stamps),
        "b_stamps_in_window": len(in_window),
        "window_log": parse_window_log(log_text, t_send_wall, stamps[0][0]),
        "spans": spans,
        "n_spans": len(spans),
        "span_total_ms": round(sum(s["submit_ms"] + s["wait_ms"] for s in spans), 1),
        "span_max_len": max(s["len"] for s in spans),
        "case_seconds": round(time.time() - t_start, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="a,b,c")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--port", type=int, default=18991)
    ap.add_argument("--startup-timeout", type=int, default=900)
    args = ap.parse_args()

    scale = SCALES["smoke" if args.smoke else "full"]
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    apc_dir = outdir / "apc-s65"
    if apc_dir.exists():
        shutil.rmtree(apc_dir)  # every run cold-starts its APC dir (SPEC-64's lesson)
    apc_dir.mkdir(parents=True)
    srv_log = outdir / "serve-s65.log"

    print(f"probe cases={cases} smoke={args.smoke} port={args.port}", flush=True)
    tok = _tokenizer()
    print("tokenizer ready", flush=True)

    env = dict(_hermetic.scrub()[0])
    env.pop("YUNSHU_AUTH_TOKEN", None)
    env.update(
        {
            "YUNSHU_AUTH_DISABLED": "true",
            "YUNSHU_APC_DISK_DIR": str(apc_dir),
            "YUNSHU_APC_MEMORY_GB": "8",
            "YUNSHU_WEB_SEARCH_PROVIDER": "auto",
            "YUNSHU_WEB_SEARCH_DISABLED": "tavily,brave,exa,serper,perplexity,mojeek",
        }
    )
    root = str(Path(__file__).resolve().parents[2])
    with srv_log.open("w") as lf:
        srv = subprocess.Popen(  # noqa: S603
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                "-m",
                "yunshu_cli",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(args.port),
                "--no-console",
                "--startup-timeout",
                str(args.startup_timeout),
                "--model",
                MODEL_DIR,
            ],
            env=_hermetic.server_env(declared=env),
            stdout=lf,
            stderr=subprocess.STDOUT,
            cwd=root,
        )

        def fail(msg: str) -> int:
            print(f"FAIL: {msg}", flush=True)
            with contextlib.suppress(OSError):
                print(srv_log.read_text(errors="replace")[-3000:], flush=True)
            return 1

        try:
            ready, t0, hb = False, time.time(), 0.0
            while time.time() - t0 < args.startup_timeout:
                if srv.poll() is not None:
                    return fail("server died during startup")
                if srv_log.exists() and "Uvicorn running" in srv_log.read_text(
                    errors="replace"
                ):
                    ready = True
                    break
                if time.time() - hb >= 15:
                    hb = time.time()
                    print(
                        f"still loading... {int(time.time() - t0)}s (server alive)",
                        flush=True,
                    )
                time.sleep(5)
            if not ready:
                return fail(f"server not ready in {args.startup_timeout}s")
            print(f"server up after {int(time.time() - t0)}s", flush=True)

            with urllib.request.urlopen(
                f"http://127.0.0.1:{args.port}/v1/models", timeout=10
            ) as r:
                model = json.load(r)["data"][0]["id"]

            results: list[dict] = []
            for case in cases:
                rec = run_case(case, model, tok, scale, args.port, srv_log)
                if rec is None:
                    return fail(f"case {case} failed closed")
                results.append(rec)
                with (outdir / "s65-span.jsonl").open("w") as f:
                    for r in results:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                brief = {k: v for k, v in rec.items() if k != "spans"}
                print(
                    f"case {case}: {json.dumps(brief, ensure_ascii=False)}", flush=True
                )

            summary = {
                "probe": "s65-span-beside-decode",
                "scale": scale,
                "cases": results,
                "finished": time.time(),
            }
            (outdir / "s65-span.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=1)
            )
            return 0
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=30)
            except subprocess.TimeoutExpired:
                srv.kill()


if __name__ == "__main__":
    sys.exit(main())
