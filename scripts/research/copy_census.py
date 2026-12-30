"""Why the prompt-copy drafter proposes so rarely on a file rewrite: a per-round trace of every ``CopyRows.propose`` call.

    python scripts/research/copy_census.py MODEL --out OUT.json [--draft default|DIR] [--port 18992] [--tree DIR]

A server starts with this file as its entry (``--serve``): ``CopyRows.propose`` (the one entry every drafter uses: the MTP head, the
Qwen3.5 and Flash-Next DFlash rows) prints, per row per round, the drafter's state before and after the call (rounds left silent, misses,
the windowed copy gain against the model's tokens per round, the longest backward match found, the run length proposed), and
``CopyRows.drop`` prints each finished request's full token context. The driver sends three unforced code-rewrite requests
(speed_vs_stock's code prompt) and writes the trace plus the contexts. ``copy_sim.py`` replays the contexts offline.
Fails closed: no trace lines is an error.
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
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PREFIX = "COPY_TRACE "


def reason(rec: dict, min_match: int, confident: int) -> str:
    """Why a round did / did not propose a copy, from one trace record (the logic of CopyDrafter.draft, in order)."""
    if rec["run_len"]:
        return "proposed"
    if not rec["copyable"]:
        return "not_copyable"
    if rec["width"] < 2:
        return "width"
    if rec["silent_before"] > 0:
        return "silent_backoff"
    lm = rec["last_match"]
    if lm == 0:
        return "no_match"
    if lm < min_match:
        return "match_below_min"
    if lm < confident and rec["gain"] < rec["tpr"]:
        return "gain_below_model"
    return "other"


def install() -> None:
    from yunshu_engine.blocks.copy_draft import CopyRows

    original, dropper = CopyRows.propose, CopyRows.drop

    def propose(self, row, cap=None):
        track = self.rows.get(id(row))
        silent_before = track.copier._silent if track is not None else 0
        run = original(self, row, cap)
        track = self.rows.get(id(row))
        c = track.copier
        room = row.req.max_tokens - row.generated - 1
        width = min(self.depth, room, self.depth if cap is None else cap)
        print(
            PREFIX
            + json.dumps(
                dict(
                    kind="round",
                    label=self.label,
                    row=id(row) % 100000,
                    gen=row.generated,
                    ctx=len(row.context),
                    depth=self.depth,
                    width=width,
                    min_match=self.config.min_match,
                    confident=self.config.confident_match,
                    silent_before=silent_before,
                    silent_after=c._silent,
                    misses=c._misses,
                    gain=round(c._copy_gain, 2),
                    tpr=round(c._model_tpr, 2),
                    wide=c._wide,
                    last_match=c.last_match,
                    copyable=bool(self.copyable(row)),
                    run_len=len(run),
                    tentative=self.tentative,
                )
            ),
            flush=True,
        )
        return run

    def drop(self, rows):
        for row in rows:
            print(
                PREFIX
                + json.dumps(
                    dict(
                        kind="context",
                        label=self.label,
                        prompt_len=len(row.req.ids),
                        context=[int(t) for t in row.context],
                        min_match=self.config.min_match,
                        depth=self.depth,
                    )
                ),
                flush=True,
            )
        return dropper(self, rows)

    CopyRows.propose, CopyRows.drop = propose, drop


def parse(text: str) -> list[dict]:
    return [
        json.loads(ln.split(PREFIX, 1)[1]) for ln in text.splitlines() if PREFIX in ln
    ]


def summarize(records: list[dict]) -> dict:
    rounds = [r for r in records if r["kind"] == "round"]
    if not rounds:
        raise ValueError("no round records")
    mm, conf = rounds[0]["min_match"], rounds[0]["confident"]
    hist: dict[str, int] = {}
    for r in rounds:
        k = reason(r, mm, conf)
        hist[k] = hist.get(k, 0) + 1
    lms = sorted(r["last_match"] for r in rounds)

    def q(p):
        return lms[min(len(lms) - 1, int(p * len(lms)))]

    return {
        "rounds": len(rounds),
        "reasons": hist,
        "last_match_quantiles": {
            "p10": q(0.1),
            "p50": q(0.5),
            "p90": q(0.9),
            "max": lms[-1],
        },
        "share_match_ge": {
            str(t): round(sum(1 for x in lms if x >= t) / len(lms), 3)
            for t in (4, 6, 8, 12, 24)
        },
    }


def driver(args) -> int:
    here = Path(__file__).resolve()
    sys.path.insert(0, str(here.parent))
    sys.path.insert(0, str(here.parents[2] / "python"))
    import speed_vs_stock as svs
    from served_window import free_port

    svs.PROMPT_KIND = "code"
    svs.NO_THINKING = args.no_thinking
    tree = str(Path(args.tree or here.parents[2]).resolve())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".server.log")
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=os.path.join(tree, "python"),
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_APC_DISK="0",
        YUNSHU_HOST="127.0.0.1",
        YUNSHU_CONSOLE="0",
    )
    if args.draft != "default":
        env["YUNSHU_DRAFT"] = args.draft
    port = free_port(args.port)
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
            str(port),
            "--no-console",
        ],
        cwd=tree,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    tokens = []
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
        for i in range(4):
            body = {
                "model": "default",
                "messages": svs.make_prompt(i),
                "max_tokens": svs.N_TOKENS,
                **svs.thinking_extras(),
                "temperature": 0,
            }
            req = urllib.request.Request(
                url + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=900) as r:
                tokens.append(json.loads(r.read())["usage"])
    finally:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, 9)
        proc.wait(30)
        log.close()
    records = parse(log_path.read_text(errors="replace"))
    if not any(r["kind"] == "round" for r in records):
        print(
            "no COPY_TRACE round lines: the model has no copy drafter or the hook was not reached",
            file=sys.stderr,
        )
        return 1
    doc = {
        "model": args.model,
        "draft": args.draft,
        "usage": tokens,
        "summary": summarize(records),
        "records": records,
    }
    out.write_text(json.dumps(doc))
    print(json.dumps(doc["summary"]))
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
    ap.add_argument("--draft", default="default")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument("--tree")
    a = ap.parse_args(argv)
    if not 18990 <= a.port <= 18998:
        print("port must be 18990-18998", file=sys.stderr)
        return 2
    return driver(a)


if __name__ == "__main__":
    sys.exit(main())
