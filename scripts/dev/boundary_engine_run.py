#!/usr/bin/env python3
"""G10 engine leg (GB13): load a model and generate with ``yunshu_gateway`` unimportable.

The engine must serve without the gateway. A GPU job (``gpuq submit --short -- python scripts/dev/boundary_engine_run.py --model DIR``): an import
hook raises ImportError for every ``yunshu_gateway`` import and records the engine module that asked; the engine then loads the checkpoint
and streams a few tokens. Exit 0 only when generation succeeded and every recorded importer is in ENGINE_TO_GATEWAY of
tests/unit/test_import_boundaries.py (the shrink-only allowlist: a module that still reaches for the gateway but survives the failure is
listed there). A generation that fails is a break and is printed with the importers. The allowlist empties as ARCH removes the reverse imports;
at release it must be empty (audit F16).
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
hits: dict[str, set[str]] = {}


class Blocked(ImportError):
    pass


class Finder:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] != "yunshu_gateway":
            return None
        f, importer = sys._getframe(1), "?"
        while f is not None:
            g = f.f_globals.get("__name__", "")
            if g.split(".")[0] == "yunshu_engine":
                importer = g
                break
            f = f.f_back
        hits.setdefault(importer, set()).add("yunshu_gateway")
        raise Blocked(f"{name} is blocked for the engine")


def allowlist() -> dict[str, list[str]]:
    spec = importlib.util.spec_from_file_location("boundaries", ROOT / "tests/unit/test_import_boundaries.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.ENGINE_TO_GATEWAY  # type: ignore[no-any-return]


async def run(model: str, tokens: int) -> dict:
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    from yunshu_engine.model_manager import ModelType, _detect_model_type

    text = _detect_model_type(model) == ModelType.LLM
    engine = Engine(model, EngineConfig(), text_mode=True) if text else Engine(model, EngineConfig())
    await engine.start()
    n, out = 0, ""
    async for ev in engine.generate_stream(
        messages=[{"role": "user", "content": "Say hello in five words."}], max_tokens=tokens, temperature=0
    ):
        n += 1
        out += str(getattr(ev, "text", "") or "")
    await engine.stop()
    return {"events": n, "text": out[:80]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=8)
    a = ap.parse_args(argv)
    sys.meta_path.insert(0, Finder())
    try:
        res = asyncio.run(run(a.model, a.tokens))
        ok = res["events"] > 0
    except BaseException as exc:  # noqa: BLE001 - a break is the finding
        res, ok = {"error": f"{type(exc).__name__}: {exc}"[:300]}, False
    seen = {k: sorted(v) for k, v in hits.items()}
    allow = allowlist()
    new = {k: v for k, v in seen.items() if sorted(set(v) - set(allow.get(k, ())))}
    print("RESULT " + json.dumps({"generated": ok, "result": res, "importers": seen, "not_allowlisted": new}))
    return 0 if ok and not new else 1


if __name__ == "__main__":
    raise SystemExit(main())
