"""Which Metal kernels the served prefill dispatches, from the real server path (Flash-Next, 27B, any mlx-vlm model).

Run through gpuq (the metalrt interposer is inserted into the server process):

    python scripts/research/prefill_census.py MODEL --out OUT.json [--port 18991]

A server starts with DYLD_INSERT_LIBRARIES=libmetalrt_trace2.dylib and this file as its entry (``--serve``), which wraps
``RoundDriver._prefill_step`` (the call every prefill step goes through) to print the chunk's rows and
wall time and, when the flag file exists, to capture that one chunk's dispatches (``metalrt_cap_begin`` / ``metalrt_cap_end``) and
name them (``metalrt_profile``: pipeline-state function name, count, GPU time). The profile replays the captured dispatches on the live
buffers, so the request that carries it produces garbage: a profiling run, never a speed number. A kernel whose name contains
"nax" runs on the M5's matrix units. Fails closed: no capture line or zero dispatches is an error.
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
import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PREFIX = "PREFILL_CENSUS "


def is_nax(name: str) -> bool:
    return "nax" in name.lower()


def summarize(profile: dict) -> dict:
    """Kernel mix of one ``metalrt_profile`` document: NAX vs other dispatches and the top kernels."""
    rows = profile.get("top", [])
    total = sum(int(t["count"]) for t in rows)
    nax = sum(int(t["count"]) for t in rows if is_nax(t["name"]))
    return {
        "dispatches_listed": total,
        "nax_dispatches": nax,
        "other_dispatches": total - nax,
        "nax_kernels": sorted({t["name"] for t in rows if is_nax(t["name"])}),
        "top": rows[:25],
    }


def parse_census_lines(text: str) -> tuple[list[dict], list[dict]]:
    """(chunk rows, capture documents) from a server log."""
    chunks, caps = [], []
    for line in text.splitlines():
        if PREFIX not in line:
            continue
        doc = json.loads(line.split(PREFIX, 1)[1])
        (caps if doc.get("kind") == "capture" else chunks).append(doc)
    return chunks, caps


def install() -> None:
    import mlx.core as mx

    from yunshu_engine.round_driver.driver import RoundDriver

    flag = os.environ["PREFILL_CENSUS_FLAG"]
    lib = ctypes.CDLL(os.environ["DYLD_INSERT_LIBRARIES"])
    lib.metalrt_cap_end.restype = ctypes.c_int
    lib.metalrt_profile.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.metalrt_profile.restype = ctypes.c_int
    original = RoundDriver._prefill_step

    def step(self, waiting, decoding):
        mx.synchronize()
        capture = os.path.exists(flag)
        before = sum(r.done for r in waiting)
        start = time.perf_counter()
        if capture:
            lib.metalrt_cap_begin()
        out = original(self, waiting, decoding)
        mx.synchronize()
        wall = time.perf_counter() - start
        rows = sum(r.done for r in waiting) - before
        print(
            PREFIX
            + json.dumps(dict(kind="chunk", rows=rows, wall_s=wall, captured=capture)),
            flush=True,
        )
        if capture and rows < 256:
            lib.metalrt_cap_end()  # too small to be the prompt's body: drop it, keep the flag for the next step
        if capture and rows >= 256:
            os.unlink(flag)
            n = lib.metalrt_cap_end()
            buf = ctypes.create_string_buffer(1 << 18)
            m = lib.metalrt_profile(80, buf, 1 << 18)
            prof = json.loads(buf.raw[:m].decode())
            print(
                PREFIX
                + json.dumps(
                    dict(kind="capture", dispatches=n, rows=rows, profile=prof)
                ),
                flush=True,
            )
        return out

    RoundDriver._prefill_step = step


def _chat(url: str, content: str, max_tokens: int) -> dict:
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as resp:
        out = json.loads(resp.read())
    out["wall_s"] = time.perf_counter() - t0
    return out


def driver(args) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from speed_vs_stock import make_prompt

    here = Path(__file__).resolve()
    sys.path.insert(0, str(here.parents[2] / "python"))
    from yunshu_verify import paths as host

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    flag = out.with_suffix(".flag")
    flag.unlink(missing_ok=True)
    log_path = out.with_suffix(".server.log")
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=str(here.parents[2] / "python"),
        DYLD_INSERT_LIBRARIES=str(host.METALRT / "libmetalrt_trace2.dylib"),
        PREFILL_CENSUS_FLAG=str(flag),
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_APC_DISK="0",
        YUNSHU_HOST="127.0.0.1",
        YUNSHU_DRAFT="off",
        YUNSHU_CONSOLE="0",
    )
    log = open(log_path, "w")  # noqa: SIM115
    proc = subprocess.Popen(
        [
            sys.executable,
            str(here),
            "--serve",
            "serve",
            "--model",
            args.model,
            "--port",
            str(args.port),
            "--no-console",
        ],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{args.port}"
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
        prompt = make_prompt(0)[0]["content"]
        _chat(url, prompt, 4)  # warm: kernel compiles, caches
        timings = []
        for i in (1, 2, 3):  # unperturbed chunk walls (the wrapper only synchronizes)
            r = _chat(url, make_prompt(i)[0]["content"], 2)
            timings.append(
                {"wall_s": r["wall_s"], "prompt_tokens": r["usage"]["prompt_tokens"]}
            )
        flag.write_text("1")
        _chat(url, make_prompt(4)[0]["content"], 2)  # the captured request
    finally:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, 9)
        proc.wait(30)
        log.close()
    chunks, caps = parse_census_lines(log_path.read_text(errors="replace"))
    if not caps or not caps[0].get("dispatches"):
        print(
            "no capture (or zero dispatches): interposer not loaded or chunk hook not called",
            file=sys.stderr,
        )
        return 1
    cap = caps[0]
    doc = {
        "model": args.model,
        "chunks": chunks,
        "request_walls": timings,
        "capture_rows": cap["rows"],
        "capture_dispatches": cap["dispatches"],
        "summary": summarize(cap["profile"]),
        "profile": cap["profile"],
    }
    out.write_text(json.dumps(doc, indent=1))
    s = doc["summary"]
    print(
        json.dumps(
            {k: doc[k] for k in ("capture_rows", "capture_dispatches")}
            | {k: s[k] for k in ("nax_dispatches", "other_dispatches", "nax_kernels")}
        )
    )
    return 0


def main() -> int:
    _hermetic.scrub(in_place=True)
    argv = sys.argv[1:]
    if argv[:1] == ["--serve"]:
        install()
        from yunshu_cli import main as cli

        sys.argv = [sys.argv[0], *argv[1:]]
        cli()
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18991)
    a = ap.parse_args(argv)
    if not 18990 <= a.port <= 18998:
        print("port must be 18990-18998", file=sys.stderr)
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from served_window import free_port

    a.port = free_port(a.port)
    return driver(a)


if __name__ == "__main__":
    sys.exit(main())
