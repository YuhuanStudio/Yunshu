"""One capture job of the quality gate: a hooked server for one arm, the request groups of its paths, the records on disk.

    python -m kldcap.qrun --arm NAME --model DIR --tree TREE --out DIR --server A|C|ref [--paths plain,rows,...] [--mode M] [--variants id,...]
                          [--env K=V ...] [--python PY] [--shard k/n]

``--server A`` serves plain / rows / chunk and ``B`` long / spec (draft off, APC off); ``C`` serves apc (APC on); ``ref`` serves the reference arm
(dense fp32 attention, exact fp32 GatedDeltaNet recurrence, every window cold in one piece). The job exits nonzero at the first request that
does not leave its record (fail closed). Records already on disk are not captured again.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

SETTINGS_A = {
    "YUNSHU_DRAFT": "off",
    "YUNSHU_APC_DISK": "0",
    "YUNSHU_APC_MEMORY_GB": "0",
    "YUNSHU_NEXT_TURN_PREFILL": "off",
    "YUNSHU_CONSOLE": "0",
    "YUNSHU_AUTH_DISABLED": "1",
}
SETTINGS_C = {**SETTINGS_A, "YUNSHU_APC_MEMORY_GB": "8"}
SETTINGS_B = SETTINGS_A
SETTINGS_REF = {
    **SETTINGS_A,
    "YUNSHU_PREFILL_ATTENTION": "stock",
    "YUNSHU_QSA_SPARSE_PREFILL": "0",
}
EXPECT = {  # request group -> the paths its records land in
    "plain": ("prefill", "decode"),
    "rows": ("rows",),
    "chunk": ("chunk",),
    "long": ("long_prefill", "long_decode"),
    "spec": ("spec",),
    "apc": ("apc_prefill", "apc_decode"),
    "ref": ("ref",),
}


def ask(url: str, model: str, text: str, max_tokens: int) -> dict:
    body = dict(model=model, prompt=text, max_tokens=max_tokens, temperature=0)
    req = urllib.request.Request(
        url + "/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": "Bearer k"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            reply = json.load(r)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"/v1/completions {exc.code}: {exc.read()[:300]!r}") from exc
    usage = reply.get("usage") or {}
    return dict(
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        cached=int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        ),
        wall_s=round(time.perf_counter() - t0, 2),
    )


def outputs(out: Path, variants: list[str], group) -> list[Path]:
    wids = [r.wid for r in group.reqs if not r.seed]
    return [
        out / v / p / f"{w}.npz"
        for v in variants
        for p in EXPECT[group.name]
        for w in wids
    ]


def run_group(srv, out: Path, group, variants: list[str], log: list) -> None:
    from . import qplan  # noqa: F401  (the plan document is the group's own dict)

    want = outputs(out, variants, group)
    if want and all(p.is_file() for p in want):
        return
    plan = out / "_plan.json"
    tmp = out / "_plan.json.tmp"
    tmp.write_text(json.dumps(group.doc()))
    tmp.rename(plan)
    results: list[dict] = [{}] * len(group.reqs)
    errors: list[str] = []

    def one(i, r):
        try:
            results[i] = dict(
                wid=r.wid, **ask(srv.url, srv.model_id, r.text, r.max_tokens)
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{r.wid}: {exc}")

    if group.concurrent:
        ts = [
            threading.Thread(target=one, args=(i, r)) for i, r in enumerate(group.reqs)
        ]
        [t.start() for t in ts]
        [t.join() for t in ts]
    else:
        for i, r in enumerate(group.reqs):
            one(i, r)
    if errors:
        raise RuntimeError("; ".join(errors))
    log.extend(results)
    time.sleep(0.05)
    missing = [str(p.relative_to(out)) for p in want if not p.is_file()]
    if missing:
        raise RuntimeError(
            f"the capture hooks wrote no record for {missing[:4]} (group {group.name}; results {results})"
        )
    print(
        json.dumps(
            dict(group=group.name, wids=[r.wid for r in group.reqs], results=results)
        ),
        flush=True,
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tree", required=True)
    p.add_argument("--python")
    p.add_argument("--out", required=True)
    p.add_argument("--server", choices=["A", "B", "C", "ref"], required=True)
    p.add_argument("--paths", default="")
    p.add_argument("--mode", default="base")
    p.add_argument("--variants", default="id")
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--shard", default="0/1")
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="pilot: only the first N request groups of each path",
    )
    p.add_argument(
        "--summary", help="file the job's result line goes to (gpuq's {out})"
    )
    a = p.parse_args(argv)

    from yunshu_verify.target import Server

    from . import capture, qplan

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    variants = a.variants.split(",")
    arch = capture.detect_arch(a.model, decode=True)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(capture.tokenizer_dir(a.model))
    rows, _ = qplan.corpus()
    k, n = (int(x) for x in a.shard.split("/"))
    groups: list = []
    if a.server == "ref":
        groups = qplan.shard(qplan.reference_group(tok, rows), k, n)
    else:
        kinds = [x for x in a.paths.split(",") if x] or list(qplan.GROUPS[a.server])
        for kind in kinds:
            if kind not in qplan.GROUPS[a.server]:
                raise SystemExit(f"path {kind} is not served by server {a.server}")
            built = qplan.build(tok, rows, kind)
            groups += (
                built[: a.limit * (2 if kind == "apc" else 1)] if a.limit else built
            )
    settings = {"A": SETTINGS_A, "B": SETTINGS_B, "C": SETTINGS_C, "ref": SETTINGS_REF}[
        a.server
    ] | dict(kv.split("=", 1) for kv in a.env if kv.startswith("YUNSHU_"))
    env = {
        kk: vv
        for kk, vv in (kv.split("=", 1) for kv in a.env)
        if not kk.startswith("YUNSHU_")
    }
    py = a.python or sys.executable
    argv_srv = [
        py,
        str(HERE / "qhooks.py"),
        "serve",
        "ref" if a.server == "ref" else a.arm,
        arch,
        a.mode,
        a.variants,
        "serve",
        "-m",
        a.model,
        "--host",
        "127.0.0.1",
    ]
    for kk, vv in sorted(settings.items()):
        argv_srv += ["--set", f"{kk}={vv}"]
    argv_srv += ["--port"]
    tree = Path(a.tree)
    proc_env = {
        "QG_DIR": str(out),
        "PYTHONPATH": f"{tree / 'python'}:{tree}:{HERE.parent}",
        **env,
    }
    log: list = []
    t0 = time.perf_counter()
    srv = Server(
        Path(a.model),
        {},
        out / f"_server.{a.server}.{k}of{n}.log",
        argv=argv_srv,
        proc_env=proc_env,
    )
    try:
        srv.wait_ready()
        loaded = time.perf_counter() - t0
        ask(srv.url, srv.model_id, "Say hi.", 4)
        (out / "_plan.json").unlink(missing_ok=True)
        for g in groups:
            run_group(srv, out, g, variants, log)
    finally:
        srv.stop()
        (out / "_plan.json").unlink(missing_ok=True)
    result = dict(
        job=os.environ.get("GPUQ_JOB_ID", ""),
        arm=a.arm,
        server=a.server,
        variants=variants,
        groups=len(groups),
        load_s=round(loaded, 1),
        wall_s=round(time.perf_counter() - t0, 1),
        requests=log,
    )
    (out / f"_done.{a.server}.{k}of{n}.json").write_text(json.dumps(result))
    if a.summary:
        Path(a.summary).write_text(
            json.dumps(dict(ok=True, wall_s=result["wall_s"])) + "\n"
        )
    print(json.dumps(dict(ok=True, wall_s=result["wall_s"], load_s=result["load_s"])))
    os.environ.pop("QG_DIR", None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
