"""One batched job per big MoE model: served decode speed, spec acceptance, resident ladder, swap attribution,
sync / read breakdown and mmap page-cache release, driven through a real server (never in-process MLX).

  bigmoe_serve_probe.py MODEL OUT.json [--arms resident streamed] [--sessions 4] [--tokens 200]

Arm ``resident`` (YUNSHU_ESTREAM_RESIDENT=0, YUNSHU_GENERIC_HEAD=off: the checkpoint without its draft head,
nothing streamed): a context ladder (1K / 8K / 16K / 32K prompt tokens from the agent transcript) of streamed
chat requests, decode tok/s per rung. Arm ``streamed`` (automatic plan, YUNSHU_GENERIC_HEAD=request): agentic
windows, each sent plain and with ``spec_decode`` (windows / drafted / accepted from the server's row log line, per
position when the line carries it), then the server's own estream stats (hit rate, GiB read, sync / read /
remap / build seconds, written at shutdown) and the page-cache release experiment (msync(MS_INVALIDATE) and
madvise(DONTNEED) over the checkpoint shards; file-backed pages before / after). A memory sampler (every 5 s)
records swap used, compressor pages, file-backed pages, free pages and the server's RSS; every result carries the
Metal limit the server planned with. A request that fails is recorded as an error, never dropped.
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
import glob
import hashlib
import importlib.util
import json
import mmap
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

PY = host.PYTHON
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CORPUS = str(host.BUILD_ROOT / "kld-corpus/v1")
SAMPLES: list[dict] = []


def heartbeat() -> None:
    """gpuq kills a job that prints nothing for 10 minutes; a slow load must still look alive."""
    import threading

    def beat():
        while True:
            time.sleep(60)
            print("heartbeat", flush=True)

    threading.Thread(target=beat, daemon=True).start()


def vm() -> dict:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))

    def g(name):
        m = re.search(name + r":\s+(\d+)", out)
        return int(m.group(1)) * page / 2**30 if m else None

    swap = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True
    ).stdout
    used = re.search(r"used = ([\d.]+)M", swap)
    return dict(
        file_backed_gib=g("File-backed pages"),
        compressor_gib=g("Pages occupied by compressor"),
        free_gib=g("Pages free"),
        swap_used_gib=float(used.group(1)) / 1024 if used else None,
    )


def sampler(pid: int, stop: threading.Event):
    while not stop.is_set():
        s = vm()
        rss = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()
        s["rss_gib"] = int(rss) / 2**20 if rss else None
        s["t"] = time.time()
        SAMPLES.append(s)
        stop.wait(5)


def policy():
    """expert_policy loaded by path: it is numpy-only, the package import would pull in the whole engine."""
    spec = importlib.util.spec_from_file_location(
        "expert_policy", f"{REPO}/python/yunshu_engine/expert_policy.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def install_profile(model, work, profile_npz):
    """Put a held-out routing profile where the engine of this arm (HOME=work/home) looks for its learned one."""
    ep = policy()
    with np.load(profile_npz) as z:
        counts = {
            int(k[2:]): z[k].astype(np.float64) for k in z.files if k.startswith("c/")
        }
    return str(ep.save_learned_profile(model, counts, work + "/home/.yunshu"))


def estream_snapshot(base):
    """The server's own expert-streaming counters (None when the debug route is not there)."""
    try:
        for m in httpx.get(base + "/debug/models", timeout=20).json().get("models", []):
            st = (m.get("stats") or {}).get("expert_streaming")
            if st:
                return st
    except Exception:
        return None
    return None


def estream_delta(a, b):
    if not a or not b:
        return None
    d = {k: b[k] - a[k] for k in ("hits", "misses", "evictions", "bytes_read")}
    n = d["hits"] + d["misses"]
    d["hit_rate"] = d["hits"] / n if n else None
    d["time_s"] = {k: round(b["time_s"][k] - a["time_s"][k], 4) for k in b["time_s"]}
    dc = d["time_s"].get("dec_calls", 0)
    if dc:  # per decode layer call, milliseconds
        d["per_decode_call_ms"] = {
            k: round(1000 * d["time_s"][k] / dc, 3)
            for k in ("dec_sync", "dec_post", "dec_gap")
        }
    return d


def start_server(model, work, env_extra):
    os.makedirs(work + "/home", exist_ok=True)
    port = next(
        p
        for p in range(18990, 18999)
        if socket.socket().connect_ex(("127.0.0.1", p)) != 0
    )
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=f"{REPO}/python",
        YUNSHU_MODEL=model,
        YUNSHU_AUTH_DISABLED="true",
        HOME=work + "/home",
        HF_HUB_OFFLINE="1",
        PYTHONUNBUFFERED="1",
        YUNSHU_CONSOLE="0",
    )
    env.update(env_extra)
    logp = work + "/server.log"
    log = open(logp, "w")
    proc = subprocess.Popen(
        [
            PY,
            "-m",
            "uvicorn",
            "--app-dir",
            f"{REPO}/python",
            "yunshu_gateway.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=REPO,
        env=_hermetic.server_env(declared=env),
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            raise RuntimeError("server exited during load: see " + logp)
        if time.time() - t0 > 2400:
            proc.terminate()
            raise RuntimeError("server load timeout")
        try:
            if httpx.get(base + "/health", timeout=5).json().get("status") in (
                "ok",
                "healthy",
                "ready",
            ):
                break
        except Exception:
            pass
        time.sleep(3)
    return proc, base, logp, time.time() - t0


def chat(base, model, prompt, tokens, spec):
    body = {
        "model": os.path.basename(model),
        "temperature": 0,
        "max_tokens": tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": prompt}],
    }
    if spec:
        body["spec_decode"] = True
    t0 = time.perf_counter()
    first = last = None
    n = 0
    h = hashlib.sha256()
    usage = None
    with httpx.stream(
        "POST", base + "/v1/chat/completions", json=body, timeout=1800
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for c in ev.get("choices", []):
                d = c.get("delta", {})
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    h.update(
                        (
                            d.get("content")
                            or d.get("reasoning_content")
                            or d.get("reasoning")
                        ).encode()
                    )
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    n += 1
    ct = (usage or {}).get("completion_tokens", n)
    dec = (
        (ct - 1) / (last - first)
        if first and last and last > first and ct > 1
        else None
    )
    return dict(
        prompt_tokens=(usage or {}).get("prompt_tokens"),
        completion_tokens=ct,
        text_sha=h.hexdigest()[:16],
        ttft_s=None if first is None else first - t0,
        decode_tok_s=dec,
        wall_s=time.perf_counter() - t0,
    )


def chat_with_stats(base, model, prompt, tokens, spec):
    a = estream_snapshot(base)
    x = chat(base, model, prompt, tokens, spec)
    x["estream"] = estream_delta(a, estream_snapshot(base))
    return x


def row_stats(logp, offset):
    txt = open(logp).read()[offset:]
    lines = [x for x in txt.splitlines() if "row:" in x and "windows" in x]
    m = (
        re.search(
            r"(\d+) windows, (\d+) drafted, (\d+) accepted, (\d+) tokens", lines[-1]
        )
        if lines
        else None
    )
    d = re.search(r"depths ([\d: -]+) pos ([\d. -]+)\)", lines[-1]) if lines else None
    row = (
        dict(zip(("windows", "drafted", "accepted", "tokens"), map(int, m.groups())))
        if m
        else None
    )
    if row is not None and d:
        row["depths"] = {
            int(k): int(v)
            for k, v in (x.split(":") for x in d.group(1).split() if ":" in x)
        }
        row["pos_accept"] = [float(x) for x in d.group(2).split() if x != "-"]
    return (row, lines[-1][-300:] if lines else None)


def release_experiment(model):
    out = dict(before=vm())
    maps = []
    for f in sorted(glob.glob(model + "/*.safetensors")):
        fd = os.open(f, os.O_RDONLY)
        size = os.fstat(fd).st_size
        mm = mmap.mmap(fd, size, prot=mmap.PROT_READ)
        maps.append((fd, mm, size))
    out["mapped"] = vm()
    for fd, mm, size in maps:
        mm.madvise(mmap.MADV_DONTNEED)
    out["after_madvise_dontneed"] = vm()
    out["note"] = (
        "madvise(MADV_DONTNEED) over read-only shard mappings; msync(MS_INVALIDATE) not measured (python mmap hides the address)"
    )
    for fd, mm, size in maps:
        mm.close()
        os.close(fd)
    out["after_unmap"] = vm()
    return out


def corpus_windows(chars):
    text = open(f"{CORPUS}/agent-32k-0.txt").read()
    return text[:chars]


def share_arm(arm):
    """'ds90' -> 0.90: seeded profile, RESIDENT share 90 percent (the share only; there is no warm-layer setting)."""
    m = re.fullmatch(r"ds(\d+)(?:b(\d+))?(?:[pmas](\d+))?", arm)
    return int(m.group(1)) / 100 if m else None


def arm_extra_env(arm):
    """'ds90b4' -> YUNSHU_MTP_BLOCK_SIZE=4 (the draft ceiling: block size - 1 drafts); 'ds90p97' -> the lossy cold-expert
    pruning option at routing coverage 0.97 ('m' = 'p' = mode mask, 'a' = alias, 's' = skip; 2 digits are hundredths, 4 digits
    ten-thousandths: ds100a9139 = alias at 0.9139). Both suffixes may combine in that order (ds90b4p97)."""
    m = re.fullmatch(r"ds(\d+)(?:b(\d+))?(?:([pmas])(\d+))?", arm)
    env = {}
    if m and m.group(2):
        env["YUNSHU_MTP_BLOCK_SIZE"] = m.group(2)
    if m and m.group(4):
        digits = m.group(4)
        env["YUNSHU_ESTREAM_PRUNE_COVERAGE"] = (
            f"{int(digits) / 10 ** len(digits):.{len(digits)}f}"
        )
        mode = {"a": "alias", "s": "skip"}.get(m.group(3))
        if mode:
            env["YUNSHU_ESTREAM_PRUNE_MODE"] = mode
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--arms", nargs="+", default=["resident", "streamed"])
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--rungs", type=int, nargs="+", default=[1024, 8192, 16384, 32768])
    ap.add_argument(
        "--profile",
        help="routing profile npz installed as the learned profile of the seeded arms",
    )
    a = ap.parse_args()
    heartbeat()
    wired = subprocess.run(
        ["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True
    ).stdout.strip()
    res = dict(model=a.model, arms={}, iogpu_wired_limit_mb=wired)
    base_dir = os.path.dirname(os.path.abspath(a.out))
    errors = 0
    for arm in a.arms:
        env = (
            {"YUNSHU_ESTREAM_RESIDENT": "0", "YUNSHU_GENERIC_HEAD": "off"}
            if arm == "resident"
            else {"YUNSHU_ESTREAM_RESIDENT": "0.65", "YUNSHU_GENERIC_HEAD": "request"}
            if arm.startswith("streamed65")
            else {
                "YUNSHU_ESTREAM_RESIDENT": f"{share_arm(arm):.2f}",
                "YUNSHU_GENERIC_HEAD": "request",
            }
            if share_arm(arm)
            else {"YUNSHU_GENERIC_HEAD": "request"}
        )
        env["YUNSHU_DEBUG_ROUTES"] = "true"
        env.update(arm_extra_env(arm))
        work = f"{base_dir}/{os.path.basename(a.out)}.{arm}"
        os.makedirs(work, exist_ok=True)
        r = dict(env=env, requests=[])
        res["arms"][arm] = r
        if arm == "streamed65_seeded" or share_arm(arm):
            if not a.profile:
                r["error"] = "arm needs --profile"
                errors += 1
                continue
            r["profile_installed"] = install_profile(a.model, work, a.profile)
        SAMPLES.clear()
        try:
            proc, base, logp, load_s = start_server(a.model, work, env)
        except Exception as e:
            r["error"] = f"load: {e}"
            errors += 1
            continue
        r["load_s"] = load_s
        r["after_load"] = vm()
        m = re.search(
            r"expert streaming: (\d+) layers.*\((\d+) of (\d+) slots loaded at attach, (\d+) layers filled completely\)",
            open(logp).read(),
        )
        r["attach"] = (
            dict(
                zip(
                    ("layers", "seeded_slots", "slots", "warm_layers"),
                    map(int, m.groups()),
                )
            )
            if m
            else None
        )
        seeded = arm == "streamed65_seeded" or bool(share_arm(arm))
        if seeded and (not r["attach"] or r["attach"]["seeded_slots"] == 0):
            r["error"] = (
                f"{arm}: the profile was not engaged at load ({r['attach']})"  # fails closed: no evidence, no result
            )
            errors += 1
        if r.get("error"):
            proc.terminate()
            proc.wait(60)
            json.dump(res, open(a.out, "w"), indent=1)
            continue
        try:
            st = httpx.get(base + "/v1/yunshu/status", timeout=10).json()
            r["status_memory"] = {
                k: st.get(k) for k in ("memory", "metal", "device") if k in st
            }
        except Exception as e:
            r["status_error"] = str(e)
        stop = threading.Event()
        th = threading.Thread(target=sampler, args=(proc.pid, stop), daemon=True)
        th.start()
        try:
            chat(base, a.model, "Say hi.", 8, False)
            if arm == "resident":
                for rung in a.rungs:
                    prompt = (
                        corpus_windows(int(rung * 3.6))
                        + "\n\nContinue the work: write the next step."
                    )
                    off = len(open(logp).read())
                    try:
                        x = chat(base, a.model, prompt, a.tokens, False)
                    except Exception as e:
                        x = dict(error=str(e))
                        errors += 1
                    x.update(rung=rung, mode="plain")
                    r["requests"].append(x)
                    print(arm, x, flush=True)
            else:
                # cold prefill TTFT and reply identity (the layer-major prefill verdict of 11-25 is recorded in the bigmoe handoff)
                for rung in (8192, 32768):
                    prompt = (
                        corpus_windows(int(rung * 3.6))
                        + "\n\nContinue the work: write the next step."
                    )
                    try:
                        x = chat(base, a.model, prompt, 32, False)
                    except Exception as e:
                        x = dict(error=str(e))
                        errors += 1
                    x.update(rung=rung, mode="cold_prefill")
                    r["requests"].append(x)
                    print(arm, x, flush=True)
                if arm.startswith("streamed65") or share_arm(arm):
                    # decode ladder: plain then spec on the same prompt (identical replies are the check)
                    for rung in (1024, 8192, 32768):
                        prompt = (
                            corpus_windows(int(rung * 3.6))
                            + "\n\nContinue the work: write the next step."
                        )
                        for mode in ("plain", "spec"):
                            off = len(open(logp).read())
                            try:
                                x = chat_with_stats(
                                    base, a.model, prompt, a.tokens, mode == "spec"
                                )
                                x["row"], x["row_line"] = row_stats(logp, off)
                            except Exception as e:
                                x = dict(error=str(e))
                                errors += 1
                            x.update(rung=rung, mode="ladder_" + mode)
                            r["requests"].append(x)
                            print(arm, x, flush=True)
                text = open(f"{CORPUS}/agent-8k-0.txt").read()
                step = max(len(text) // max(a.sessions, 1), 1)
                for i in range(a.sessions):
                    frag = text[i * step : i * step + 14000]
                    prompt = (
                        "Here is a fragment of a working session:\n\n"
                        + frag
                        + "\n\nContinue the work: write the next step."
                    )
                    for mode in ("plain", "spec", "plain", "spec"):
                        off = len(open(logp).read())
                        try:
                            x = chat_with_stats(
                                base, a.model, prompt, a.tokens, mode == "spec"
                            )
                            x["row"], x["row_line"] = row_stats(logp, off)
                        except Exception as e:
                            x = dict(error=str(e))
                            errors += 1
                        x.update(session=i, mode=mode)
                        r["requests"].append(x)
                        print(arm, x, flush=True)
        finally:
            stop.set()
            th.join(10)
            r["samples"] = SAMPLES[:]
            r["peak"] = {
                k: max((s[k] for s in SAMPLES if s.get(k) is not None), default=None)
                for k in (
                    "swap_used_gib",
                    "compressor_gib",
                    "file_backed_gib",
                    "rss_gib",
                )
            }
        if arm == "streamed":
            r["release"] = release_experiment(a.model)
        proc.terminate()
        try:
            proc.wait(60)
        except Exception:
            proc.kill()
        log = open(logp).read()
        r["estream_log"] = [
            x[-400:]
            for x in log.splitlines()
            if "expert streaming" in x
            or "streaming plan" in x.lower()
            or "plan_resident" in x
            or "resident" in x
            and "GiB" in x
        ][:20]
        json.dump(res, open(a.out, "w"), indent=1)
    json.dump(res, open(a.out, "w"), indent=1)
    print("complete" if not errors else f"FAILED with {errors} errors", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
