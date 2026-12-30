"""SPEC-204: one checkpoint load, served rows, idle returns and unload (gpuq only).

The launcher re-execs with hermetic.scrub before importing the engine. No HTTP
server, credentials or production state are used. Text labels use prompt_len and
are checked against served counts; media rows record their additional tokens. Timing is end to end,
including one counter observation during the lifecycle row. HoL timings have no
counter observations while the two requests overlap. Census is diagnostic: array
views overlap, so its count is never presented as exclusive owned bytes.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import logging
import statistics
import time
from pathlib import Path

from scripts.research import prompt_len


def delivery(times: list[float], started: float) -> dict:
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    return {
        "ttft_s": times[0] - started if times else None,
        "max_gap_s": max(gaps, default=None),
        "p95_gap_s": sorted(gaps)[min(len(gaps) - 1, int(len(gaps) * 0.95))]
        if gaps
        else None,
        "median_gap_s": statistics.median(gaps) if gaps else None,
        "delivery_chunks": len(times),
    }


def prompt(tokenizer, tokens: int, tag: str) -> str:
    unit = f"Record {tag}: the harbour archive contains dated shipping reports. "
    return prompt_len.fit_text(tokenizer, unit, tokens)


def image_content(text: str, count: int) -> list[dict]:
    from PIL import Image

    parts = [{"type": "text", "text": text}]
    for i in range(count):
        data = io.BytesIO()
        Image.new("RGB", (512, 512), (i * 23 % 256, 80, 160)).save(data, "PNG")
        parts.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(data.getvalue()).decode()
                },
            }
        )
    return parts


async def sample(engine, *, manager=None, census: bool = False) -> dict:
    from yunshu_engine.engine_work import run_unowned

    def read():
        import mlx.core as mx

        from yunshu_gateway import memory_ledger

        memory_ledger.reset_host_cache()
        row = memory_ledger.collect(manager, engine)
        row["peak_bytes"] = int(mx.get_peak_memory())
        if census:
            from yunshu_engine.memory_census import census as holders

            row["census"] = holders(min_mib=1, collect_first=False)
            row["census_note"] = (
                "view bytes overlap; below-floor and native allocations are not counted"
            )
        return row

    return await run_unowned(read)


async def request(
    engine, text, name, *, tokens=64, observe=None, target_tokens=None
) -> dict:
    started, times, ids, last = time.monotonic(), [], [], None
    row = {"name": name, "requested_max_tokens": tokens}
    try:
        async for out in engine.generate_stream(
            messages=[{"role": "user", "content": text}],
            max_tokens=tokens,
            ignore_eos=True,
            temperature=0,
            seed=204,
            enable_thinking=False,
        ):
            if out.error:
                raise RuntimeError(out.error)
            last = out
            if out.new_token_ids:
                times.append(time.monotonic())
                ids.extend(out.new_token_ids)
                if observe is not None:
                    row["live_memory"] = await observe()
                    observe = None
        row.update(
            {
                "prompt_tokens": getattr(last, "prompt_tokens", 0),
                "completion_tokens": getattr(last, "completion_tokens", 0),
                "cached_tokens": getattr(last, "cached_tokens", 0),
                "finish_reason": getattr(last, "finish_reason", None),
                "token_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            }
        )
        if target_tokens is not None:
            row["target_prompt_tokens"] = target_tokens
            prompt_len.check_served_length(target_tokens, row)
        row["complete"] = bool(times) and row["finish_reason"] in (
            "length",
            "stop",
            "budget",
        )
        if not row["complete"]:
            row["error"] = (
                "stream ended without delivered tokens or a normal finish reason"
            )
    except Exception as exc:  # the refusal is part of the deciding measurement
        row.update(error=f"{type(exc).__name__}: {exc}", complete=False)
    row.update(delivery(times, started), wall_s=time.monotonic() - started)
    print(json.dumps({k: v for k, v in row.items() if k != "live_memory"}), flush=True)
    return row


async def run(args) -> int:
    from yunshu_engine import settings
    from yunshu_engine.model_manager import ModelManager

    settings.set_override("YUNSHU_SPEC_CALIBRATE", "0")
    settings.set_override("YUNSHU_ORPHAN_GRACE_SECONDS", "0")
    # APC uses its default policy in an empty hermetic HOME; do not import the
    # user's budgets or checkpoints. The run reports its actual limits.
    manager = ModelManager()
    manager.register_model(
        "p3",
        args.model,
        estimated_bytes=sum(
            p.stat().st_size for p in Path(args.model).glob("*.safetensors")
        ),
    )
    engine = None
    report = {
        "model": args.model,
        "stages": {},
        "requests": [],
        "failures": [],
        "scope": "in-process manager lifecycle; no HTTP, gateway keep-warm tick, model-switch, aux-mix or eight-hour receipt",
    }
    stages, requests, failures = (
        report["stages"],
        report["requests"],
        report["failures"],
    )

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))

    async def record(text, name, **kw):
        row = await request(engine, text, name, **kw)
        requests.append(row)
        save()
        return row

    stages["before_load"] = await sample(None, manager=manager)
    began = time.monotonic()
    try:
        engine = await manager.get_engine("p3")  # exactly one load in this job
        report["load_s"] = time.monotonic() - began
        report["load_stage_seconds"] = getattr(engine, "_load_stage_seconds", {})
        stages["loaded"] = await sample(engine, manager=manager)
        await record("Write a short description of a lighthouse.", "warm")
        stages["warm"] = await sample(engine, manager=manager)
        for length in args.sizes:
            text = prompt(engine._tokenizer, length, str(length))
            await record(
                text,
                f"lifecycle-{length}",
                observe=lambda: sample(engine, manager=manager),
                target_tokens=length,
            )
            stages[f"after-{length}"] = await sample(engine, manager=manager)
            # Same prefix on return: retain the actual cached-token evidence in
            # the memory owners; this does not assert identity with a cold reply.
            await record(text, f"return-{length}", target_tokens=length)
            long = asyncio.create_task(
                record(
                    prompt(engine._tokenizer, length, f"hol-{length}"),
                    f"hol-long-{length}",
                    target_tokens=length,
                )
            )
            await asyncio.sleep(args.stagger_s)
            short = await record("Name three rivers.", f"hol-short-{length}")
            long_row = await long
            if long_row.get("cached_tokens", 0) > max(64, length // 100):
                failures.append(
                    f"hol-long-{length}: cached prefix invalidates the cold-prefill cell"
                )
            if short["ttft_s"] is None or short["ttft_s"] > 3:
                failures.append(
                    f"short TTFT beside {length}: {short['ttft_s']} s (target 3 s)"
                )
            if args.images:
                image = await record(
                    image_content(text, args.images), f"images-{length}"
                )
                image["text_target_tokens"] = length
                image["length_note"] = (
                    "media tokens are additional; prompt_tokens is the served length"
                )
                # An error/refusal must leave the engine able to serve another row.
                recovery = await record("Name one river.", f"recovery-{length}")
                if not recovery["complete"]:
                    failures.append(f"recovery failed after images-{length}")
        stages["holders_after_rows"] = await sample(
            engine, manager=manager, census=True
        )
        for idle in args.idle_seconds:
            await asyncio.sleep(idle)
            stages[f"idle-{idle}"] = await sample(engine, manager=manager)
            await record("Name one river.", f"after-idle-{idle}")
        stages["before_unload"] = await sample(engine, manager=manager)
    except Exception as exc:
        failures.append(f"lifecycle: {type(exc).__name__}: {exc}")
    finally:
        try:
            await manager.unload_model("p3", force=True)
            await asyncio.sleep(args.settle_s)
            stages["unloaded"] = await sample(None, manager=manager, census=True)
        except Exception as exc:
            failures.append(f"unload: {type(exc).__name__}: {exc}")
        for row in requests:
            if not row["complete"]:
                failures.append(f"{row['name']}: {row.get('error', 'incomplete')}")
        before = stages["before_load"]["mlx"].get("active_bytes")
        after = stages.get("unloaded", {}).get("mlx", {}).get("active_bytes")
        report["unload_retained_bytes"] = (
            after - before if before is not None and after is not None else None
        )
        if (
            report["unload_retained_bytes"] is None
            or report["unload_retained_bytes"] > 64 << 20
        ):
            failures.append(
                f"unload retained {report['unload_retained_bytes']} bytes (allowance 64 MiB)"
            )
        report["complete"] = not failures
        save()
        print(
            json.dumps({"complete": report["complete"], "failures": failures}),
            flush=True,
        )
    return 0 if report["complete"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=[8192, 32768, 131072])
    parser.add_argument("--images", type=int, default=0)
    parser.add_argument(
        "--idle-seconds", nargs="+", type=float, default=[0, 2, 30, 120]
    )
    parser.add_argument("--stagger-s", type=float, default=0.05)
    parser.add_argument("--settle-s", type=float, default=2)
    args = parser.parse_args()
    if (
        not Path(args.model).is_dir()
        or not (Path(args.model) / "config.json").is_file()
    ):
        parser.error("--model must be an existing local checkpoint")
    if any(n <= 0 for n in args.sizes) or args.images < 0:
        parser.error("sizes must be positive and images nonnegative")
    if args.idle_seconds != sorted(args.idle_seconds) or any(
        n < 0 for n in [*args.idle_seconds, args.stagger_s, args.settle_s]
    ):
        parser.error("idle offsets must be sorted and all waits nonnegative")
    logging.basicConfig(level=logging.INFO)
    return asyncio.run(run(args))


if __name__ == "__main__":
    # The only allowed inherited state is the local checkpoint/runtime, never
    # credentials or serving configuration. The helper sets an isolated HOME.
    import os
    import sys

    from yunshu_verify.hermetic import scrub

    if "--hermetic-child" not in sys.argv:
        env, _home = scrub()
        root = Path(__file__).resolve().parents[2]
        env["PYTHONPATH"] = str(root / "python") + os.pathsep + str(root)
        os.execve(
            sys.executable,
            [sys.executable, __file__, "--hermetic-child", *sys.argv[1:]],
            env,
        )
    sys.argv.remove("--hermetic-child")
    raise SystemExit(main())
