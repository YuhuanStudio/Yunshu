"""What stays in memory after the server unloads a model, and who holds it.

``unload_holder.py OUT.json --case NAME=MODEL_DIR[:DRAFT] ... [--loads 3]``: each load goes through ``ModelManager``
as the server's does, answers once, cancels a second answer and is unloaded. Rows are written as they come and a
case already in OUT is skipped, so a stopped job goes on where it was. Needs the GPU (run under gpuq).
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import logging
import sys
import weakref
from pathlib import Path

LEAK_BYTES = 1 << 29
PROMPT = "Write a long story about a lighthouse keeper on a stormy coast."


def parse_case(text: str) -> tuple[str, str, str]:
    """``NAME=MODEL_DIR[:DRAFT]``."""
    name, _, rest = text.partition("=")
    path, _, draft = rest.partition(":")
    if not name or not path:
        raise ValueError(f"not NAME=MODEL_DIR[:DRAFT]: {text!r}")
    return name, path, draft


def done_cases(rows: list[dict], loads: int) -> set[str]:
    """Cases with every load recorded."""
    seen: dict[str, int] = {}
    for row in rows:
        seen[row["case"]] = seen.get(row["case"], 0) + 1
    return {name for name, n in seen.items() if n >= loads}


async def answer(engine, *, cancel_after: int | None = None) -> int:
    """The tokens received; with ``cancel_after`` the client goes away once it has that many."""
    stream = engine.generate_stream(
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=400, temperature=0.0, enable_thinking=False, ignore_eos=True,
    )  # fmt: skip
    got = 0
    async for out in stream:
        if out.error:
            raise RuntimeError(out.error)
        got += len(out.new_token_ids or ())
        if cancel_after is not None and got >= cancel_after:
            break
    await stream.aclose()
    return got


async def one_load(manager, model_id: str, refs: list) -> dict:
    """Load, answer, cancel, unload. ``refs`` gets weak references to the engine and the model's modules."""
    engine = await manager.get_engine(model_id)
    model = engine._model
    modules = [m for _, m in model.named_modules()]
    refs.extend(weakref.ref(x) for x in (engine, model, *modules))
    del model, modules
    got = await answer(engine)
    cut = await answer(engine, cancel_after=50)
    del engine
    await asyncio.sleep(1.0)
    if not await manager.unload_model(model_id):
        raise SystemExit("unload refused")
    return {"tokens": got, "cancelled_at": cut}


async def run(args) -> None:
    import mlx.core as mx
    from reload_census import chain_to_root, footprint_bytes, holders

    from yunshu_engine import settings
    from yunshu_engine.model_manager import ModelManager

    said: list[str] = []

    class Keep(logging.Handler):
        def emit(self, record):
            if "Unloaded model" in record.getMessage():
                said.append(record.getMessage())

    logging.basicConfig(level=logging.WARNING)
    log = logging.getLogger("yunshu_engine.model_manager")
    log.setLevel(logging.INFO)
    log.addHandler(Keep())
    rows = json.loads(args.out.read_text()) if args.out.exists() else []
    manager = ModelManager()
    for name, path, draft in args.case:
        if name in done_cases(rows, args.loads):
            continue
        rows = [r for r in rows if r["case"] != name]
        settings.clear_overrides()
        if draft:
            settings.set_override("YUNSHU_DRAFT", draft)
        manager.register_model(
            name, path, estimated_bytes=sum(p.stat().st_size for p in Path(path).glob("*.safetensors")),
        )  # fmt: skip
        for load in range(1, args.loads + 1):
            refs: list = []
            said.clear()
            row = {"case": name, "load": load, **await one_load(manager, name, refs)}
            row.update(
                said=said[-1] if said else None,
                active_gb=round(mx.get_active_memory() / 2**30, 2),
                footprint_gb=round(footprint_bytes() / 2**30, 2),
            )
            alive = [r() for r in refs if r() is not None]
            row["alive"] = sorted({type(o).__name__ for o in alive})[:12]
            row["alive_n"] = len(alive)
            gc.collect()
            gc.collect()
            mx.clear_cache()
            row["active_after_gc_gb"] = round(mx.get_active_memory() / 2**30, 2)
            alive = [r() for r in refs if r() is not None]
            row["alive_after_gc"] = len(alive)
            if mx.get_active_memory() > LEAK_BYTES:
                if alive:
                    row["chains"] = [
                        chain_to_root(o)
                        for o in (
                            alive[0],
                            alive[1:2][-1] if len(alive) > 1 else alive[0],
                        )
                    ]
                row["globals"] = [[root, round(n / 2**30, 2)] for n, root in holders(8)]
            del alive
            rows.append(row)
            args.out.write_text(json.dumps(rows, indent=1))
            print(json.dumps(row), flush=True)
    print("complete", flush=True)


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--case", action="append", type=parse_case, required=True)
    p.add_argument("--loads", type=int, default=3)
    asyncio.run(run(p.parse_args(argv)))


if __name__ == "__main__":
    main(sys.argv[1:])
