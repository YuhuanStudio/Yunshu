"""One-server pilot of the interior prompt checkpoint (GPU; submit through gpuq).

    python inline_ckpt_pilot.py --model DIR --port 18993 --work-dir DIR --out OUT.json [--set K=V ...]

Sends, on one Qwen4 server: a cold prompt A of ~1100 tokens (its last 64-aligned checkpoint is a few rows before its end), the
same prompt again (replay / restore at the checkpoint), a prompt B that shares only A's first tokens up to that checkpoint, and the
same cold prompt shape with the cache off for the TTFT floor. Prints and records TTFT, prompt tokens and cached tokens of each, the
engagement counters and the ``fn_span`` log lines. Exits nonzero when the follow-up does not restore the checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import omlx_gap_bench as bench  # noqa: E402


def ask(url: str, name: str, messages: list[dict], extra: dict | None = None) -> dict:
    body = {
        "model": name,
        "messages": messages,
        "max_tokens": 8,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        **(extra or {}),
    }
    import json as _json
    import time

    req = urllib.request.Request(
        url + "/v1/chat/completions",
        _json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    usage = None
    text = []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = _json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    first = first or time.perf_counter()
                    text.append(piece)
    if usage is None or first is None:
        raise RuntimeError("no usage or no content")
    return {
        "ttft_s": round(first - t0, 4),
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        ),
        "text": "".join(text),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=18993)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yunshu-bin", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--mode", default="off")
    args = ap.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(
        port=args.port,
        model=args.model,
        engine="yunshu",
        mode=args.mode,
        drafter=None,
        yunshu_bin=args.yunshu_bin,
        set=args.set,
        env=[],
    )
    server, name = bench.build_server(ns, work)
    url = f"http://127.0.0.1:{args.port}"
    out: dict = {}
    rc = 1
    try:
        server.start()
        ask(url, name, [{"role": "user", "content": "warm up " + "x " * 40}])
        # calibrate: words for a prompt whose last aligned checkpoint is 24..48 rows before its end
        seed = "pilotA"
        words = 700
        for _ in range(12):
            n = ask(url, name, bench.doc_messages(seed + str(words), words))[
                "prompt_tokens"
            ]
            if 24 <= (n - 1) % 64 + 1 <= 48 and n > 1000:
                break
            words += 1 if (n - 1) % 64 + 1 < 24 or n <= 1000 else -1
        a_msgs = bench.doc_messages("pilotA", words)
        out["A_cold"] = ask(url, name, a_msgs)
        n = out["A_cold"]["prompt_tokens"]
        out["checkpoint"] = (n - 1) // 64 * 64
        out["A_again"] = ask(url, name, a_msgs)
        # B shares A's text and adds a sentence at the end: it diverges after A's user text, i.e. after the checkpoint
        b_msgs = [
            {
                "role": "user",
                "content": a_msgs[0]["content"] + " Also name three colours.",
            }
        ]
        out["B_prefix"] = ask(url, name, b_msgs)
        log = (work / "server.log").read_text(errors="replace")
        out["fn_span"] = [l for l in log.splitlines() if "fn_span" in l][-8:]
        out["replay"] = [l for l in log.splitlines() if "replay" in l][-4:]
        try:
            st = json.loads(
                urllib.request.urlopen(url + "/v1/yunshu/status", timeout=10).read()
            )
            out["optimizations"] = {
                k: v
                for k, v in (st.get("optimizations") or {}).items()
                if "inline" in k or "apc_store" in k
            }
        except Exception as exc:  # noqa: BLE001
            out["status_error"] = repr(exc)
        ok = (out["B_prefix"]["cached_tokens"] or 0) >= out["checkpoint"]
        out["restored_ok"] = ok
        rc = 0 if ok else 1
    finally:
        server.stop()
        Path(args.out).write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
