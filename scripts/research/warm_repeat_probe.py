"""Warm-repeat drift probe: one server, the same prompt N times with max_tokens=1; per request ttft header, cached
tokens, wall, and the /v1/yunshu/cache + /status snapshots (saved raw). Exits nonzero if a request fails or is not cached.
Run under gpuq. Usage: warm_repeat_probe.py --model DIR --out DIR [--n 40] [--ctx 500]"""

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
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

FILLER = " ".join(f"ledger volume {i} sits on shelf {i % 17}" for i in range(4000))


def get(port, path):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=20) as r:
            return json.load(r)
    except Exception as e:  # snapshot is best effort
        return {"error": str(e)}


def post(port, text):
    body = json.dumps(
        {
            "model": "m",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 1,
            "temperature": 0,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        body,
        {"Content-Type": "application/json"},
    )
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
        hdr = dict(r.headers)
    wall = (time.perf_counter() - t) * 1000
    cached = int(
        ((out.get("usage") or {}).get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        )
        or 0
    )
    ttft = float(hdr.get("X-Yunshu-TTFT-Ms") or hdr.get("x-yunshu-ttft-ms") or "nan")
    return ttft, cached, wall, out["usage"].get("prompt_tokens")


def mix(a, out):
    import httpx

    from yunshu_verify.pairedspeed import Sampler, default_workloads

    ws = default_workloads()
    client = httpx.Client(base_url=f"http://127.0.0.1:{a.port}", timeout=900)
    s = Sampler(client, "m", ws, 64)
    rows = []
    for i in range(a.n):
        row = {"i": i}
        for w in ws:
            r = s.sample(w, f"n{i}")
            row[w.name] = round(r.get("ttft_ms") or 0, 1) if "ttft" in w.name else None
        st = get(a.port, "/v1/yunshu/status").get("memory", {})
        row["cache_n"] = get(a.port, "/v1/yunshu/cache").get("count")
        row["active_gb"], row["cache_gb"], row["footprint_gb"] = (
            st.get("active_gb"),
            st.get("cache_gb"),
            st.get("footprint_gb"),
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    (out / "mix_rows.json").write_text(json.dumps(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18991)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--words", type=int, default=450)
    ap.add_argument(
        "--mix",
        action="store_true",
        help="the paired-speed workload mix (decode, warm, prefix, cold) instead of one repeated prompt",
    )
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    home = out / "home"
    home.mkdir(exist_ok=True)
    env = dict(_hermetic.scrub()[0], HOME=str(home), YUNSHU_MODEL=a.model)
    p = subprocess.Popen(
        [
            sys.executable,
            *(
                ["scripts/research/sampling_serve.py"]
                if os.environ.get("SAMPLE_OUT")
                else ["-m", "yunshu_cli"]
            ),
            "serve",
            "--model",
            a.model,
            "--port",
            str(a.port),
        ],
        env=_hermetic.server_env(declared=env),
        stdout=open(out / "server.log", "wb"),  # noqa: SIM115
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    rc = 1
    try:
        for _ in range(600):
            if p.poll() is not None:
                raise SystemExit(f"server exited rc={p.returncode}")
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{a.port}/v1/models", timeout=2
                )
                break
            except Exception:
                time.sleep(1)
        else:
            raise SystemExit("server not ready")
        if a.mix:
            mix(a, out)
            rc = 0
            return
        text = (
            " ".join(FILLER.split()[: a.words])
            + "\nQuestion: which volume is on shelf 12?"
        )
        rows = []
        post(a.port, "Say hello.")
        for i in range(a.n + 1):  # request 0 fills the cache
            ttft, cached, wall, ptoks = post(a.port, text)
            cache = get(a.port, "/v1/yunshu/cache")
            status = get(a.port, "/v1/yunshu/status")
            if i % 10 == 0 or i == a.n:
                (out / f"snap{i:03d}.json").write_text(
                    json.dumps(
                        {"cache": cache, "status": status}, indent=1, default=str
                    )
                )
            rows.append(
                {
                    "i": i,
                    "ttft_ms": ttft,
                    "cached": cached,
                    "wall_ms": round(wall, 1),
                    "prompt_tokens": ptoks,
                    "cache_json_len": len(json.dumps(cache, default=str)),
                    "status_json_len": len(json.dumps(status, default=str)),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
            if i and not cached:
                raise SystemExit(f"request {i}: cached_tokens=0")
        (out / "rows.json").write_text(json.dumps(rows))
        w = [r["ttft_ms"] for r in rows[1:]]
        k = max(len(w) // 4, 1)
        print(
            f"ttft first{k} median={sorted(w[:k])[k // 2]:.1f} last{k} median={sorted(w[-k:])[k // 2]:.1f}",
            flush=True,
        )
        rc = 0
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
    sys.exit(rc)


main()
