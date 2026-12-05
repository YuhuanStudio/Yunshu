"""Mixed-modality admission probe: concurrent LLM streams next to concurrent non-LLM (rerank) requests on one small server.

Both engines go through the memory ledger's one admission decision (``MemoryLedger.judge``); the LLM runner also reports the KV its running requests have not
materialized yet, which every other host's admission counts as taken. This checks, fail closed, that with normal memory every request answers 200 (no 503, no
refusal), that the verdict counters moved (the non-LLM requests were judged), and records the LLM streams' TTFT and chunk gaps alone and with the rerank load, so
two trees (``--tree``) can be compared.

    python -m yunshu_verify.mixed --out result.json [--tree <checkout>] [--models-dir DIR]     # one gpuq job per tree
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from pathlib import Path


class Load:
    """The probe's fixed load shape (a namespace, not tuning knobs)."""

    LLM_ID = "qwen2.5-3b-instruct-4bit"
    RERANK_ID = "qwen3-reranker-0.6b-4bit"
    STREAMS = 4
    CHAT_TOKENS = 150
    RERANKS = 6
    RERANK_DOCS = 32
    RERANK_AFTER_S = 0.5
    REPS = 3
    PROMPT = (
        "Write a long, detailed story about a lighthouse keeper. Do not stop early."
    )


def one_stream(client, model: str, rec: dict) -> None:
    """One streamed chat; ``rec`` gets ttft_s, wall_s, gaps (inter-chunk seconds) or ``error``."""
    t0 = time.perf_counter()
    times: list[float] = []
    body = {
        "model": model,
        "stream": True,
        "max_tokens": Load.CHAT_TOKENS,
        "temperature": 0,
        "messages": [{"role": "user", "content": Load.PROMPT}],
    }
    try:
        with client.stream("POST", "/v1/chat/completions", json=body, timeout=300) as r:
            if r.status_code != 200:
                rec["error"] = f"chat -> {r.status_code}"
                return
            for line in r.iter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                try:
                    delta = (json.loads(line[5:]).get("choices") or [{}])[0].get(
                        "delta"
                    ) or {}
                except ValueError:
                    continue
                if (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                ):
                    times.append(time.perf_counter())
    except Exception as e:  # noqa: BLE001 - recorded, the probe fails closed on it
        rec["error"] = repr(e)
        return
    if len(times) < Load.CHAT_TOKENS // 3:
        rec["error"] = f"only {len(times)} chunks"
        return
    rec.update(
        ttft_s=times[0] - t0,
        wall_s=times[-1] - t0,
        gaps=[b - a for a, b in zip(times, times[1:], strict=False)],
    )


def one_rerank(client, model: str, rec: dict, delay: float) -> None:
    time.sleep(delay)
    docs = [
        f"Document {i}: "
        + "the lighthouse keeper climbed the stairs and lit the lamp. " * 6
        for i in range(Load.RERANK_DOCS)
    ]
    t0 = time.perf_counter()
    try:
        r = client.post(
            "/v1/rerank",
            json={"model": model, "query": "who lit the lamp", "documents": docs},
            timeout=300,
        )
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)
        return
    rec["status"], rec["wall_s"] = r.status_code, time.perf_counter() - t0
    if r.status_code != 200:
        rec["error"] = f"rerank -> {r.status_code}: {r.text[:120]}"


def scenario(client, llm: str, rerank: str | None) -> dict:
    chats: list[dict] = [{} for _ in range(Load.STREAMS)]
    rer: list[dict] = [{} for _ in range(Load.RERANKS if rerank else 0)]
    threads = [
        threading.Thread(target=one_stream, args=(client, llm, c)) for c in chats
    ]
    threads += [
        threading.Thread(
            target=one_rerank, args=(client, rerank, r, Load.RERANK_AFTER_S + 0.15 * i)
        )
        for i, r in enumerate(rer)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ok = [c for c in chats if "error" not in c]
    gaps = [g for c in ok for g in c["gaps"]]
    return {
        "chat_errors": [c["error"] for c in chats if "error" in c],
        "rerank_errors": [r["error"] for r in rer if "error" in r],
        "ttft_s": statistics.median(c["ttft_s"] for c in ok) if ok else None,
        "wall_s": statistics.median(c["wall_s"] for c in ok) if ok else None,
        "median_gap_s": statistics.median(gaps) if gaps else None,
        "max_gap_s": max(gaps) if gaps else None,
        "rerank_wall_s": statistics.median(r["wall_s"] for r in rer if "wall_s" in r)
        if any("wall_s" in r for r in rer)
        else None,
    }


def verdicts(client) -> dict | None:
    """The ledger's verdict counters, None on a tree that predates them."""
    r = client.get("/v1/yunshu/memory")
    return r.json().get("admission") if r.status_code == 200 else None


def median_of(runs: list[dict], key: str) -> float | None:
    vals = [r[key] for r in runs if r.get(key) is not None]
    return round(statistics.median(vals), 4) if vals else None


def worker(
    out: Path,
    models_dir: str | None = None,
    log_dir: Path | None = None,
    tree: Path | None = None,
    require_verdicts: bool = False,
) -> dict:
    import tempfile

    from . import session
    from .hol import served_ids
    from .target import Server

    entry = session.catalog_entry(Load.LLM_ID)
    dirs = session.model_dirs(models_dir)
    root = Path(tempfile.mkdtemp(prefix="verify-mixed-", dir=log_dir or None))
    root, links = session.build_models_dir(entry, [Load.RERANK_ID], dirs, root)
    primary = session.resolve_model_dir(entry, dirs)
    srv = Server(
        primary,
        session.SESSION_ENV,
        (log_dir or Path(tempfile.gettempdir())) / "mixed-probe.log",
        tree=tree,
        models_dir=root,
    )
    try:
        srv.wait_ready()
        c = srv.client()
        by_name = served_ids(c, links)
        llm = by_name[primary.name]
        rer = by_name[
            session.resolve_model_dir(session.catalog_entry(Load.RERANK_ID), dirs).name
        ]
        r = c.post("/v1/models/load", json={"model": rer}, timeout=900)
        if r.status_code != 200:
            raise RuntimeError(f"load {rer} -> {r.status_code}: {r.text[:200]}")
        scenario(c, llm, rer)  # warm both engines
        before = verdicts(c)
        alone = [scenario(c, llm, None) for _ in range(Load.REPS)]
        mid = verdicts(c)
        mixed = [scenario(c, llm, rer) for _ in range(Load.REPS)]
        after = verdicts(c)
        res = {
            "tree": str(tree) if tree else "this",
            "llm": llm,
            "rerank": rer,
            "streams": Load.STREAMS,
            "reranks": Load.RERANKS,
            "verdicts_before": before,
            "verdicts_after_alone": mid,
            "verdicts_after_mixed": after,
            "alone": {
                k: median_of(alone, k)
                for k in ("ttft_s", "wall_s", "median_gap_s", "max_gap_s")
            },
            "mixed": {
                k: median_of(mixed, k)
                for k in (
                    "ttft_s",
                    "wall_s",
                    "median_gap_s",
                    "max_gap_s",
                    "rerank_wall_s",
                )
            },
            "runs": {"alone": alone, "mixed": mixed},
        }
        res["failures"] = failures(res, require_verdicts)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        return res
    finally:
        srv.stop()


def failures(res: dict, require_verdicts: bool = False) -> list[str]:
    """Fail closed: any error, a 503, or (on a tree with the counters) no verdicts for the rerank load or a refusal."""
    bad = [
        f"{k}: {e}"
        for k, runs in res["runs"].items()
        for r in runs
        for e in (*r["chat_errors"], *r["rerank_errors"])
    ]
    bad += [
        f"{k}: no ttft"
        for k, runs in res["runs"].items()
        for r in runs
        if r["ttft_s"] is None
    ]
    mid, after = res.get("verdicts_after_alone"), res.get("verdicts_after_mixed")
    if require_verdicts and (mid is None or after is None):
        bad.append(
            "the server reports no admission verdict counters (wrong route, or a tree without them)"
        )
    if mid is not None and after is not None:
        if after["refuse"] != mid["refuse"]:
            bad.append(
                f"the mixed load was refused {after['refuse'] - mid['refuse']} time(s)"
            )
        if (
            after["admit"] + after["hold"] - mid["admit"] - mid["hold"]
            < Load.REPS * Load.RERANKS
        ):
            bad.append("the ledger judged fewer rerank requests than were sent")
    return bad


def describe(res: dict) -> str:
    return "\n".join(
        [
            f"tree {res['tree']}  verdicts {res['verdicts_before']} -> {res['verdicts_after_alone']} -> {res['verdicts_after_mixed']}",
            f"{res['streams']} streams alone: {res['alone']}",
            f"{res['streams']} streams + {res['reranks']} reranks: {res['mixed']}",
            *[f"FAILED {f}" for f in res["failures"]],
        ]
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models-dir")
    ap.add_argument("--tree", type=Path)
    ap.add_argument(
        "--require-verdicts",
        action="store_true",
        help="fail when the server reports no verdict counters (the tree under test has them)",
    )
    a = ap.parse_args(argv)
    res = worker(a.out, a.models_dir, a.out.parent, a.tree, a.require_verdicts)
    print(describe(res), flush=True)
    return 1 if res["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
