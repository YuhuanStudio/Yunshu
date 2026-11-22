"""MODV2 G-10: how the round driver's memory moves during a long output at long context, and what clear_cache every N tokens returns.

One job = one loaded server, one prompt (``--ctx`` tokens), three runs of ``--out`` tokens: base (cold), base again (warm), clear every 256 (warm: compare it with the warm base). Each run streams; a thread polls /v1/yunshu/memory and records Metal active / cache / peak
and the process footprint with the number of tokens emitted so far. Writes one JSON file; exits nonzero when a run did not produce its tokens.

    memg10.py --model-dir DIR --ctx 131072 --out 4096 --result OUT.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(
    0, str(HERE)
)  # prompt_len.py sits beside this script; the spec loader in its test does not add it
import prompt_len as pl  # noqa: E402  (length label == served usage.prompt_tokens, turn 1)

ROOT = HERE.parents[1]
FACT_TOKENS = 14.4  # measured: 560 facts ~ 11987 prompt tokens on the Qwen3.5 tokenizer


def flatten(d, prefix="") -> dict:
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix[:-1]] = d
    return out


def pick(flat: dict) -> dict:
    """active / cache / peak / footprint (bytes) out of a /v1/yunshu/memory payload."""
    out = {}
    for name in ("active", "cache", "peak", "footprint"):
        for k, v in flat.items():
            if (
                k.endswith(f"{name}_bytes")
                and not k.endswith(("footprint_peak_bytes",))
                and name not in out
            ):
                out[name] = v
    return out


def summarize(samples: list[dict], every: int = 256) -> list[dict]:
    """One row per ``every`` emitted tokens (the last sample at or below each mark), carrying MiB values."""
    rows, mark = [], 0
    for s in samples:
        while s["tokens"] >= mark:
            rows.append(
                {
                    "tokens": mark,
                    **{
                        k: round(s[k] / 2**20, 1)
                        for k in ("active", "cache", "peak", "footprint")
                        if k in s
                    },
                }
            )
            mark += every
    return rows


def run_once(
    client, model: str, text: str, out_tokens: int, poll_s: float = 0.4
) -> dict:
    import httpx

    samples: list[dict] = []
    state = {"tokens": 0, "stop": False}

    def poll():
        while not state["stop"]:
            try:
                r = client.get("/v1/yunshu/memory", timeout=10)
                if r.status_code == 200:
                    samples.append(
                        {
                            "t": time.perf_counter(),
                            "tokens": state["tokens"],
                            **pick(flatten(r.json())),
                        }
                    )
                    if len(samples) % 50 == 1:
                        print(
                            f"  ... {state['tokens']} chunks, {samples[-1]}", flush=True
                        )
            except httpx.HTTPError:
                pass
            time.sleep(poll_s)

    th = threading.Thread(target=poll, daemon=True)
    base = []
    r = client.get("/v1/yunshu/memory", timeout=30)
    base = pick(flatten(r.json()))
    th.start()
    t0 = time.perf_counter()
    first = None
    chunks = 0
    usage = {}
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": out_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": False,
    }
    with client.stream("POST", "/v1/chat/completions", json=body, timeout=3000) as resp:
        if resp.status_code != 200:
            state["stop"] = True
            raise RuntimeError(f"chat -> {resp.status_code}: {resp.read()[:200]!r}")
        for line in resp.iter_lines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            ch = (ev.get("choices") or [{}])[0].get("delta") or {}
            if ch.get("content") or ch.get("reasoning_content"):
                chunks += 1
                if first is None:
                    first = time.perf_counter()
                state["tokens"] = chunks
    t1 = time.perf_counter()
    state["stop"] = True
    th.join(2)
    toks = int(usage.get("completion_tokens") or 0)
    if toks < out_tokens * 0.9:
        raise RuntimeError(f"only {toks} of {out_tokens} tokens were produced")
    per_chunk = toks / max(chunks, 1)
    for s in samples:
        s["tokens"] = int(s["tokens"] * per_chunk)
    decode_s = t1 - (first or t0)
    return {
        "completion_tokens": toks,
        "prompt_tokens": usage.get("prompt_tokens"),
        "ttft_s": round((first or t1) - t0, 2),
        "decode_tps": round(toks / decode_s, 2) if decode_s > 0 else None,
        "baseline_mib": {k: round(v / 2**20, 1) for k, v in base.items()},
        "curve": summarize(samples),
        "n_samples": len(samples),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--out", type=int, required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--clear-every", type=int, default=256)
    ap.add_argument("--runs", default="base_cold,base_warm,clear")
    ap.add_argument("--worktree", default=str(ROOT))
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(a.worktree) / "python"))
    from yunshu_verify.executors.identity import facts
    from yunshu_verify.target import Server

    work = Path(a.result).parent
    work.mkdir(parents=True, exist_ok=True)
    flag = work / f"{Path(a.result).stem}.flag"
    flag.write_text("0")
    srv_args = [
        sys.executable,
        str(HERE / "memg10_serve.py"),
        "serve",
        "-m",
        a.model_dir,
        "--set",
        f"YUNSHU_MODELS_DIR={Path(a.model_dir).parent.parent}",
        "--host",
        "127.0.0.1",
        "--port",
    ]
    srv = Server(
        Path(a.model_dir),
        {},
        work / f"{Path(a.result).stem}.server.log",
        argv=srv_args,
        proc_env={
            "MEMG10_FLAG": str(flag),
            "PYTHONPATH": f"{Path(a.worktree) / 'python'}:{a.worktree}",
        },
    )
    res: dict = {"model_dir": a.model_dir, "ctx": a.ctx, "out": a.out, "runs": {}}
    rc = 0
    try:
        srv.wait_ready()
        client = srv.client()
        mid = client.get("/v1/models").json()["data"][0]["id"]
        # --ctx is the served prompt length (chat template included), so the text is calibrated with the model's tokenizer
        head = f"[memg10 {os.getpid()}] " + facts(int(a.ctx / FACT_TOKENS))
        text = pl.fit_text(
            pl.load_tokenizer(a.model_dir),
            head,
            a.ctx,
            suffix="\nQuestion: write a very long, detailed story.",
        )
        for name, every in (
            ("base_cold", 0),
            ("base_warm", 0),
            ("clear", a.clear_every),
        ):
            if name not in a.runs.split(","):
                continue
            flag.write_text(str(every))
            time.sleep(0.2)
            res["runs"][name] = run_once(client, mid, text, a.out)
            r = res["runs"][name]
            pl.check_served_length(a.ctx, {"prompt_tokens": r["prompt_tokens"]})
            print(
                f"{name}: {r['completion_tokens']} tok, decode {r['decode_tps']} tok/s, ttft {r['ttft_s']} s, "
                f"curve end {r['curve'][-1] if r['curve'] else None}",
                flush=True,
            )
            Path(a.result).write_text(json.dumps(res, indent=1))
    except Exception as e:  # noqa: BLE001
        print(f"memg10 FAILED: {e}", file=sys.stderr)
        res["error"] = str(e)
        rc = 1
    finally:
        Path(a.result).write_text(json.dumps(res, indent=1))
        srv.stop()
    return rc


if __name__ == "__main__":
    sys.exit(main())
