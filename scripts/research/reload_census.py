"""Load / request / unload a tiny checkpoint N times in one process and name what stays behind.

``reload_census.py MODEL_DIR [--cycles N]``. After every unload it prints Metal active bytes, the process footprint
and the grammar table bytes; after the last it walks every object reachable from the imported modules' globals and
prints which global holds how many array bytes and which survivor types grew between the first and the last cycle.
Needs the GPU (run under gpuq or m3run).
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import gc
import sys
import types
from typing import Any


def footprint_bytes() -> int:
    import ctypes
    import os

    class Info(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
            (f"f{i}", ctypes.c_uint64) for i in range(40)
        ]

    info = Info()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)):
        return 0
    return int(info.f7)  # ri_phys_footprint


def holders(limit: int = 15) -> list[tuple[int, str]]:
    """(array bytes, root) for each module global that reaches ``mx.array`` objects, largest first."""
    import mlx.core as mx

    seen: set[int] = set()
    totals: collections.Counter = collections.Counter()
    for name, module in sorted(sys.modules.items()):
        if module is None or name.split(".")[0] in ("__main__", "gc", "sys"):
            continue
        for attr, value in list(getattr(module, "__dict__", {}).items()):
            if isinstance(value, (types.ModuleType, type)):
                continue
            stack: list[Any] = [value]
            while stack:
                obj = stack.pop()
                if id(obj) in seen or isinstance(obj, (types.ModuleType, type)):
                    continue
                seen.add(id(obj))
                if isinstance(obj, mx.array):
                    totals[f"{name}.{attr}"] += obj.nbytes
                    continue
                if isinstance(obj, types.FunctionType):
                    for cell in obj.__closure__ or ():
                        try:
                            stack.append(cell.cell_contents)
                        except ValueError:  # an empty cell
                            continue
                    stack.extend(obj.__defaults__ or ())
                    continue
                stack.extend(gc.get_referents(obj))
    return [(n, root) for root, n in totals.most_common(limit)]


def chain_to_root(target: Any, depth: int = 25) -> list[str]:
    """Referrers of ``target`` up to a module's globals (breadth first): who keeps it alive."""
    roots = {
        id(m.__dict__): name for name, m in list(sys.modules.items()) if m is not None
    }
    seen = {id(target)}
    queue: list[tuple[Any, list[str]]] = [(target, [type(target).__name__])]
    own = {id(seen), id(queue)}
    best: list[str] = []
    while queue:
        obj, path = queue.pop(0)
        if len(path) > depth:
            continue
        referrers = gc.get_referrers(obj)
        own.add(id(referrers))
        for ref in referrers:
            if id(ref) in roots:
                key = next((k for k, v in ref.items() if v is obj), "?")
                return [*path, f"{roots[id(ref)]}.{key}"]
            if id(ref) in seen or id(ref) in own:
                continue
            if isinstance(ref, types.FrameType):
                # a kept frame (a stored traceback) is a real holder; the census's own frames are not
                if ref.f_code.co_filename == __file__:
                    continue
            seen.add(id(ref))
            label = type(ref).__name__
            if isinstance(ref, types.FrameType):
                label = f"frame {ref.f_code.co_qualname}:{ref.f_lineno}"
            elif isinstance(ref, dict):
                label += f"[{next((k for k, v in ref.items() if v is obj), '?')!r}]"
            elif isinstance(ref, types.FunctionType):
                label += f" {ref.__module__}.{ref.__qualname__}"
            queue.append((ref, [*path, label]))
            best = max(best, [*path, label], key=len)
    return ["no module root; longest chain:", *best]


def report_survivors() -> None:
    """A plain function on purpose: the locals of a coroutine would show up as the holder."""
    for wanted in ("Tokenizer", "Qwen3_5Tokenizer", "SwitchGLU"):
        found = [o for o in gc.get_objects() if type(o).__name__ == wanted]
        print(f"{len(found)} x {wanted}; the two oldest are held by:", flush=True)
        for n in range(min(2, len(found))):
            print("  ", " <- ".join(chain_to_root(found[n])), flush=True)


def footprint_categories() -> str:
    """The system's own split of the footprint (malloc zones, GPU buffers ...)."""
    import os
    import subprocess

    out = subprocess.run(
        ["/usr/bin/footprint", str(os.getpid())], capture_output=True, text=True
    ).stdout
    return "\n".join(out.splitlines()[:24])


def type_counts() -> collections.Counter:
    return collections.Counter(
        f"{type(o).__module__}.{type(o).__qualname__}" for o in gc.get_objects()
    )


async def cycle(manager, model_id: str) -> None:
    engine = await manager.get_engine(model_id)
    prompt = "Count from one to ten: one two three"
    # two at once: rows that decode together take the stacked paths
    await asyncio.gather(
        engine.generate(prompt, max_tokens=24, temperature=0.0),  # drafts
        engine.generate(
            "Name three colours, then repeat them.", max_tokens=24, temperature=0.0
        ),
    )
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}}
    await engine.generate(prompt, max_tokens=8, temperature=0.0, json_schema=schema)
    await asyncio.sleep(0.5)  # background prewarm
    if not await manager.unload_model(model_id):
        raise SystemExit("unload refused")


async def measure(
    model_dir: str, cycles: int, verbose: bool = False, drop_tables: bool = False
) -> list[dict]:
    """One row per cycle: ``active``, ``footprint``, ``tables`` (bytes) after the unload."""
    import mlx.core as mx

    from yunshu_engine import tool_call_grammar as tcg
    from yunshu_engine.grammar_compile import _WORKERS, ARTIFACTS
    from yunshu_engine.model_manager import ModelManager

    manager = ModelManager()
    manager.register_model("census", model_dir)
    rows = []
    first_types: collections.Counter = collections.Counter()
    for i in range(cycles):
        await cycle(manager, "census")
        _WORKERS.submit(lambda: None).result()
        if drop_tables:  # isolates what grows besides the grammar tables
            tcg._TOKENIZERS.clear()
            tcg._TOKENIZER_BYTES.clear()
            ARTIFACTS.clear()
        gc.collect()
        mx.clear_cache()
        row = {
            "active": mx.get_active_memory(),
            "footprint": footprint_bytes(),
            "heap": tcg._heap_pages_bytes(),
            "tokenizers": sum(
                "Tokenizer" in type(o).__name__ for o in gc.get_objects()
            ),
            "modules": sum(
                str(type(o).__module__).startswith(("mlx", "yunshu"))
                and hasattr(type(o), "parameters")
                for o in gc.get_objects()
            ),
            "tables": sum(tcg._TOKENIZER_BYTES.values()),
            "n_tables": len(tcg._TOKENIZERS),
        }
        rows.append(row)
        print(f"cycle {i + 1}: {row}", flush=True)
        if i == 0 and verbose:
            first_types = type_counts()
    if verbose:
        print("array bytes reachable per module global:", flush=True)
        for n, root in holders():
            print(f"  {n / 2**20:9.2f} MiB  {root}")
        grown = type_counts() - first_types
        print("object types grown since cycle 1:", grown.most_common(25))
        print(footprint_categories())
        report_survivors()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--drop-tables", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        measure(args.model, args.cycles, verbose=True, drop_tables=args.drop_tables)
    )
