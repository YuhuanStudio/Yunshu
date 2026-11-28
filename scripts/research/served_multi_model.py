#!/usr/bin/env python3
"""N-7: two families in ONE server, interleaved temperature-0 requests, each family bit-identical to that family served alone.

``served_multi_model.py run --out FILE.json [--families qwen35,flashnext]`` (inside gpuq): starts a multi-model server over
symlinks of the tiny checkpoints, sends the prompts alternating between families (sequentially, then as one concurrent
burst), stops it, serves each family alone with the same prompts and compares token ids + logprobs exactly.
``compare`` helpers are CPU-tested (tests/unit/test_served_multi_model.py). Every server is SIGKILLed on exit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

TINY = host.TINY_ROOT
PROMPTS = [
    "List three primes and then explain why 91 is not prime.",
    "Write a short haiku about autumn rain.",
    "What is 17 times 23? Show the steps.",
    "Name four colors of the rainbow in order.",
]
MAX_TOKENS = 24


def compare_family(multi: list[dict], alone: list[dict]) -> dict:
    """Exact comparison of one family's rows (same prompt order). Anything missing or shorter fails closed."""
    if not multi or len(multi) != len(alone):
        return {"ok": False, "reason": "missing or different row count", "rows": []}
    rows = []
    for i, (m, a) in enumerate(zip(multi, alone, strict=True)):
        ok = (
            bool(m.get("ids"))
            and m.get("ids") == a.get("ids")
            and m.get("logprobs") == a.get("logprobs")
        )
        ok = ok and m.get("finish") == a.get("finish") and bool(m.get("finish"))
        rows.append({"prompt": i, "ok": ok, "n": len(m.get("ids") or [])})
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


def judge(multi: dict[str, list[dict]], alone: dict[str, list[dict]]) -> dict:
    per = {f: compare_family(multi.get(f, []), alone.get(f, [])) for f in alone}
    return {
        "families": per,
        "ok": bool(per)
        and set(multi) == set(alone)
        and all(v["ok"] for v in per.values()),
    }


def request(url: str, model: str, prompt: str) -> dict:
    import httpx

    ids: list[int] = []
    lps: list[float] = []
    finish = None
    done = False
    with httpx.stream(
        "POST",
        url + "/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "stream": True,
            "logprobs": True,
        },
        timeout=300,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                done = True
                continue
            for choice in json.loads(line[6:]).get("choices", []):
                for lp in (choice.get("logprobs") or {}).get("content", []):
                    if "token_id" not in lp or "logprob" not in lp:
                        raise RuntimeError("exact token ids / logprobs unavailable")
                    ids.append(lp["token_id"])
                    lps.append(lp["logprob"])
                finish = choice.get("finish_reason") or finish
    if not done or not finish or not ids:
        raise RuntimeError("incomplete response")
    return {"ids": ids, "logprobs": lps, "finish": finish}


def _snap(snap_dir: Path, name: str) -> dict:
    import time

    (snap_dir / f"{name}.req").write_text("")
    for _ in range(100):
        if (snap_dir / f"{name}.json").exists():
            return json.loads((snap_dir / f"{name}.json").read_text())
        time.sleep(0.2)
    raise RuntimeError(f"no snapshot {name}")


def diff_snapshots(a: dict, b: dict) -> dict:
    return {
        k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)
    }


def _server(families: list[str], log: Path, snap_dir: Path | None = None):
    from research.agentic.servers import Server, start_server

    models = Path(
        tempfile.mkdtemp(prefix="multi-", dir=f"{host.BUILD_ROOT}/modv2e")
    )
    for f in families:
        (models / f).symlink_to(TINY / f)

    class Multi(Server):
        def command(self):
            from research.agentic.servers import YUNSHU_BIN

            if snap_dir is None:
                return [
                    str(YUNSHU_BIN),
                    "serve",
                    "--models-dir",
                    str(models),
                    "--port",
                    str(self.port),
                ]
            return [
                sys.executable,
                str(Path(__file__).with_name("state_diff_serve.py")),
                "serve",
                "--models-dir",
                str(models),
                "--port",
                str(self.port),
            ]

    os.environ["AGENTIC_YUNSHU_SRC"] = str(ROOT / "python")
    server, _ = start_server(
        1, lambda p: Multi("yunshu", str(models), p, log), wait_s=180.0
    )
    return server


def _rows(server, family: str) -> list[dict]:
    return [request(server.url, family, p) for p in PROMPTS]


def run_diff(a) -> int:
    """Which process-global value does one request on the second family change? qwen35 request, snapshot, flashnext
    request, snapshot, qwen35 request (compared with the first one's digest)."""
    if not (os.environ.get("GPUQ_RC") and os.environ.get("GPUQ_DEVICE")):
        raise RuntimeError("GPU work requires gpuq")
    os.environ.update(
        {"YUNSHU_APC_DISK": "0", "YUNSHU_SERVE_LOG": "0", "YUNSHU_APC_MEMORY_GB": "0"}
    )
    fams = a.families.split(",")
    snap_dir = Path(
        tempfile.mkdtemp(prefix="snap-", dir=f"{host.BUILD_ROOT}/modv2e")
    )
    os.environ["SNAP_DIR"] = str(snap_dir)
    server = None
    try:
        server = _server(fams, a.out.with_suffix(".diff.log"), snap_dir)
        r0 = request(server.url, fams[0], PROMPTS[1])
        s0 = _snap(snap_dir, "s0")
        request(server.url, fams[1], PROMPTS[1])
        s1 = _snap(snap_dir, "s1")
        r1 = request(server.url, fams[0], PROMPTS[1])
        changed = diff_snapshots(s0, s1)
        res = {"same_reply": r0["ids"] == r1["ids"], "changed": changed}
        a.out.write_text(json.dumps(res, indent=1))
        print(json.dumps({"same_reply": res["same_reply"], "n_changed": len(changed)}))
        return 0
    finally:
        if server is not None:
            server.kill()


def run(a) -> int:
    if not (os.environ.get("GPUQ_RC") and os.environ.get("GPUQ_DEVICE")):
        raise RuntimeError("GPU work requires gpuq")
    families = a.families.split(",")
    os.environ.update({"YUNSHU_APC_DISK": "0", "YUNSHU_SERVE_LOG": "0"})
    os.environ.update(dict(kv.split("=", 1) for kv in a.env))
    base = a.out.with_suffix("")
    multi: dict[str, list[dict]] = {f: [None] * len(PROMPTS) for f in families}
    burst: dict[str, list[dict]] = {f: [None] * len(PROMPTS) for f in families}
    server = None
    try:
        server = _server(families, Path(str(base) + ".multi.log"))
        for i, p in enumerate(PROMPTS):  # alternating, one at a time
            for f in families:
                multi[f][i] = request(server.url, f, p)
        errors: list[BaseException] = []

        def one(f, i, p):
            try:
                burst[f][i] = request(server.url, f, p)
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=one, args=(f, i, p))
            for i, p in enumerate(PROMPTS)
            for f in families
        ]
        [t.start() for t in threads]
        [t.join() for t in threads]
        if errors:
            raise RuntimeError(f"burst failed: {errors[0]!r}")
    finally:
        if server is not None:
            server.kill()
    # load-time vs forward-time: both families loaded, only the first family is ever asked
    unused: dict[str, list[dict]] = {}
    server = None
    try:
        server = _server(families, Path(str(base) + ".unused.log"))
        unused[families[0]] = _rows(server, families[0])
    finally:
        if server is not None:
            server.kill()
    alone: dict[str, list[dict]] = {}
    alone2: dict[str, list[dict]] = {}
    for f in families:
        for store, tag in (
            (alone, "a"),
            (alone2, "b"),
        ):  # a second alone run: the determinism control
            s = None
            try:
                s = _server([f], Path(str(base) + f".{f}.{tag}.log"))
                store[f] = _rows(s, f)
            finally:
                if s is not None:
                    s.kill()
    result = {
        "interleaved": judge(multi, alone),
        "concurrent_burst": judge(burst, alone),
        "alone_repeat": judge(alone2, alone),
        "loaded_unused": judge(unused, {families[0]: alone[families[0]]}),
        "raw": {
            "unused": unused,
            "multi": multi,
            "burst": burst,
            "alone": alone,
            "alone2": alone2,
        },
        "complete": True,
    }
    result["ok"] = (
        result["interleaved"]["ok"]
        and result["concurrent_burst"]["ok"]
        and result["alone_repeat"]["ok"]
    )
    a.out.write_text(json.dumps(result, indent=1))
    print(
        json.dumps(
            {
                k: result[k]["ok"]
                if isinstance(result[k], dict) and "ok" in result[k]
                else result[k]
                for k in result
                if k != "raw"
            }
        )
    )
    return 0 if result["ok"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["run", "diff"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--families", default="qwen35,flashnext")
    ap.add_argument(
        "--env", action="append", default=[], help="K=V server setting (all servers)"
    )
    a = ap.parse_args(argv)
    return run_diff(a) if a.cmd == "diff" else run(a)


if __name__ == "__main__":
    raise SystemExit(main())
