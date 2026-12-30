"""Cold prefill per-phase decomposition on the real server path (round driver), any model.

  prefill_phase_profile.py --model DIR --ctx 8192 32768 --out OUT.json [--env K=V ...]   (driver, one gpuq job)
  prefill_phase_profile.py --serve ...                                                    (internal: timed server)

Wraps ``RoundDriver._prefill_step`` (one eval per step, so the wall is true GPU+host time; nothing is synchronized
inside a step) and records per step: prompt span, wall, host gap since the previous step, and the fn_ttft stage
timer split (submit / wait / ckpt / head / tail ...). The driver prints per context: ttft, per-step walls,
first / middle / last step, the tail (last step wall minus its mid-step rate) and the inter-step gaps. No prompts or
outputs are kept.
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

import json
import sys
import time
from pathlib import Path

PREFIX = "PREFILL_PHASE "


def install() -> None:
    import mlx.core as mx

    from yunshu_engine.round_driver import driver as drv

    import os

    # experiment overrides of the driver's module constants (read at RoundDriver construction)
    for env, const in (
        ("PHASE_IDLE_ROWS", "IDLE_BUDGET"),
        ("PHASE_LONG_CHUNK", "LONG_CHUNK"),
        ("PHASE_LONG_FROM", "LONG_FROM"),
    ):
        if os.environ.get(env):
            setattr(drv, const, int(os.environ[env]))
    original = drv.RoundDriver._prefill_step
    last_end = [None]

    def step(self, waiting, decoding):
        mx.synchronize()
        before = {id(r): r.done for r in waiting}
        start = time.perf_counter()
        gap = None if last_end[0] is None else start - last_end[0]
        out = original(self, waiting, decoding)
        end = time.perf_counter()
        last_end[0] = end
        spans = [(before[id(r)], r.done) for r in waiting if r.done != before[id(r)]]
        print(
            PREFIX
            + json.dumps(
                dict(
                    spans=spans,
                    wall_s=end - start,
                    gap_s=gap,
                    chunk=self.chunk,
                    long_from=self.long_from,
                    long_chunk=self.long_chunk,
                    idle_budget=self.idle_budget,
                )
            ),
            flush=True,
        )
        return out

    drv.RoundDriver._prefill_step = step


def parse(text: str) -> list[dict]:
    return [
        json.loads(line.split(PREFIX, 1)[1])
        for line in text.splitlines()
        if PREFIX in line
    ]


def fn_stage_lines(text: str) -> list[str]:
    return [
        line.split("INFO", 1)[-1].strip()
        for line in text.splitlines()
        if "fn_ttft path=" in line
    ]


def summarize(steps: list[dict]) -> dict:
    walls = [s["wall_s"] for s in steps]
    rows = [sum(b - a for a, b in s["spans"]) for s in steps]
    rate = [r / w for r, w in zip(rows, walls, strict=True) if w > 0]
    mid = sorted(rate)[len(rate) // 2] if rate else 0.0
    last = steps[-1]
    last_rows = rows[-1]
    gaps = [s["gap_s"] for s in steps[1:] if s["gap_s"] is not None]
    return dict(
        steps=len(steps),
        total_step_wall_s=round(sum(walls), 4),
        total_gap_s=round(sum(gaps), 4),
        rows_per_step=sorted(set(rows)),
        median_rows_per_s=round(mid, 1),
        first_step_s=round(walls[0], 4),
        last_step_rows=last_rows,
        last_step_s=round(walls[-1], 4),
        last_step_expected_s=round(last_rows / mid, 4) if mid else None,
        tail_excess_s=round(walls[-1] - last_rows / mid, 4) if mid else None,
        by_rows={
            str(r): round(
                sum(w for w, rr in zip(walls, rows, strict=True) if rr == r)
                / rows.count(r),
                4,
            )
            for r in sorted(set(rows))
        },
        sched=dict(
            chunk=steps[0]["chunk"],
            long_from=steps[0]["long_from"],
            long_chunk=steps[0]["long_chunk"],
            idle_budget=steps[0]["idle_budget"],
        ),
    )


def driver(args) -> dict:
    import subprocess

    import tfbench as t

    popen = subprocess.Popen

    def launch(command, *a, **kw):
        command = list(command) if isinstance(command, (list, tuple)) else command
        if isinstance(command, list) and command:
            if "yunshu_cli" in command[:3]:  # <python> -m yunshu_cli serve ...
                rest = command[command.index("yunshu_cli") + 1 :]
                command = [command[0], str(Path(__file__).resolve()), "--serve", *rest]
            elif Path(command[0]).name == "yunshu":
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--serve",
                    *command[1:],
                ]
        return popen(command, *a, **kw)

    subprocess.Popen = launch
    out: dict = dict(model=args.model, env=args.env, runs={})
    srv = t.Srv(
        "yunshu",
        {
            "YUNSHU_DRAFT": "off",
            "YUNSHU_APC_DISK": "0",
            "YUNSHU_APC_MEMORY_GB": "0",
            "YUNSHU_NEXT_TURN_PREFILL": "off",
            "YUNSHU_CONSOLE": "0",
            **dict(kv.split("=", 1) for kv in args.env),
        },
        "prefillphase",
        model=args.model,
    )
    try:
        t.send(srv.url, t.req(srv.model, "Say hi.", 8))
        for ctx in args.ctx:
            for rep in range(args.reps):
                prompt = t.load_prompt(f"{args.kind}-{ctx}")
                if rep:  # a different head per repeat keeps every run cold
                    prompt = f"Run {rep}. " + prompt
                start = srv.log.stat().st_size
                row = t.send(srv.url, t.req(srv.model, prompt, 4), timeout=1800)
                text = srv.log.read_bytes()[start:].decode(errors="replace")
                steps = parse(text)
                entry = dict(
                    ttft_s=row["ttft_s"],
                    prompt_tokens=row["pt"],
                    cached=row["cached"],
                    summary=summarize(steps) if steps else None,
                    step_wall_s=[round(s["wall_s"], 4) for s in steps],
                    step_rows=[sum(b - a for a, b in s["spans"]) for s in steps],
                    gap_s=[
                        None if s["gap_s"] is None else round(s["gap_s"], 4)
                        for s in steps
                    ],
                    fn_stage=fn_stage_lines(text),
                )
                out["runs"][f"{ctx}#{rep}"] = entry
                print(
                    json.dumps(
                        {
                            f"{ctx}#{rep}": {
                                k: v
                                for k, v in entry.items()
                                if k not in ("step_wall_s", "step_rows", "gap_s")
                            }
                        }
                    ),
                    flush=True,
                )
    finally:
        srv.kill()
    return out


def main(argv=None) -> int:
    _hermetic.scrub(in_place=True)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--serve"]:
        argv.pop(0)
        install()
        from yunshu_cli import main as cli

        sys.argv = [sys.argv[0], *argv]
        cli()
        return 0
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--ctx", type=int, nargs="+", default=[8192, 32768])
    p.add_argument("--kind", default="prose")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    res = driver(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print("complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
