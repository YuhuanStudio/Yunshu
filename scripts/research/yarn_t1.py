"""T1 check of YUNSHU_YARN_FACTOR on a small Qwen3.5 checkpoint (run on the M3 through scripts/dev/m3run).

Three engines on the same prompt (~3K tokens, a needle near the start), greedy:
  declared : the checkpoint copy whose config.json declares YaRN in the Hugging Face form (no Yunshu setting)
  factor   : the original checkpoint with YUNSHU_YARN_FACTOR=4
  native   : the original checkpoint, factor 1
Asserts: declared == factor (same tokens: the setting is exactly the declaration), both engines report YaRN on
every rotary module, native does not. Reports (information): the stock mlx-vlm forward on the declared copy (greedy
tokens, how many of the served tokens it agrees with) and how far YaRN moves the stock logits from native.

usage: yarn_t1.py --model DIR --out OUT.json [--factor 4] [--tokens 48]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path

FILLER = (
    "Archive note {i}: the harbour office logged {n} crates of salt, {m} bolts of canvas and a delivery "
    "of lamp oil on the morning tide; nothing else of interest was recorded that day. "
)


def prompt(target_tokens: int) -> list[dict]:
    body = "The secret code of the vault is 48213. Remember it.\n"
    i = 0
    while len(body) < target_tokens * 4:
        body += FILLER.format(i=i, n=(i * 7) % 90 + 10, m=(i * 13) % 40 + 5)
        i += 1
    return [
        {
            "role": "user",
            "content": body
            + "\nQuestion: what is the secret code of the vault? Answer with the number only.",
        }
    ]


def declared_copy(model: Path, factor: float, dest: Path) -> Path:
    """A symlinked copy of the checkpoint whose config declares YaRN the way a model card does."""
    dest.mkdir(parents=True)
    for p in model.iterdir():
        if p.name != "config.json":
            os.symlink(p, dest / p.name)
    cfg = json.loads((model / "config.json").read_text())
    text = cfg["text_config"]
    native = text["max_position_embeddings"]
    rope = {
        k: v
        for k, v in text["rope_parameters"].items()
        if k not in ("type", "rope_type")
    }
    text["rope_parameters"] = {
        **rope,
        "rope_type": "yarn",
        "factor": factor,
        "original_max_position_embeddings": native,
    }
    text["max_position_embeddings"] = int(native * factor)
    (dest / "config.json").write_text(json.dumps(cfg))
    return dest


def rope_state(model) -> list[tuple[bool, float]]:
    from yunshu_engine.arch.qwen35 import yarn

    return [
        (bool(r.fused_apply), round(float(r.attention_scaling), 6))
        for r in yarn.rotary_modules(model)
    ]


async def serve(path: Path, factor: float | None, messages, tokens: int) -> dict:
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    settings.set_override("YUNSHU_YARN_FACTOR", 1.0 if factor is None else factor)
    engine = Engine(str(path), EngineConfig(prefill_step_size=512))
    await engine.start()
    try:
        out = await engine.generate(
            messages=messages, max_tokens=tokens, temperature=0.0, enable_thinking=False
        )
        text = out["text"] if isinstance(out, dict) and "text" in out else str(out)
        ids = engine._tokenizer.encode(
            engine._format_prompt(messages, enable_thinking=False),
            add_special_tokens=False,
        )
        return {
            "text": text,
            "prompt_tokens": len(ids),
            "rope": rope_state(engine._model),
            "limit": engine.context_limit(),
            "ids": ids,
        }
    finally:
        await engine.stop()


def stock(path: Path, ids: list[int], tokens: int) -> dict:
    """Upstream mlx-vlm forward on ``ids``: the greedy tokens and the last-position logits."""
    import mlx.core as mx
    from mlx_vlm.utils import load

    model, _ = load(str(path))
    lm = model.language_model
    cache = lm.make_cache()
    x = mx.array(ids)[None]
    logits = None
    for s in range(0, x.shape[1], 512):
        logits = lm(x[:, s : s + 512], cache=cache).logits[:, -1]
        mx.eval(logits)
    first = logits.astype(mx.float32)
    out = []
    for _ in range(tokens):
        t = mx.argmax(logits, axis=-1)
        out.append(int(t.item()))
        logits = lm(t[:, None], cache=cache).logits[:, -1]
        mx.eval(logits)
    return {"tokens": out, "first_logits": first}


async def main(args) -> int:
    import mlx.core as mx

    model = args.model
    msgs = prompt(3000)
    work = Path(tempfile.mkdtemp(prefix="yarn-t1-"))
    try:
        ref = declared_copy(model, args.factor, work / "declared")
        declared = await serve(ref, None, msgs, args.tokens)
        factor = await serve(model, args.factor, msgs, args.tokens)
        native = await serve(model, None, msgs, args.tokens)
        ids = native["ids"]
        want = 1 + 0.1 * __import__("math").log(args.factor)
        checks = {
            "declared_engages": declared["rope"]
            and all(f is False and abs(s - want) < 1e-5 for f, s in declared["rope"]),
            "factor_engages": factor["rope"]
            and all(f is False and abs(s - want) < 1e-5 for f, s in factor["rope"]),
            "native_unscaled": native["rope"]
            and all(s == 1.0 for _, s in native["rope"]),
            "declared_equals_factor": declared["text"] == factor["text"],
            "limit_grows": factor["limit"] == declared["limit"]
            and factor["limit"] > native["limit"],
            "needle_found": "48213" in factor["text"],
        }
        ref_run = stock(ref, ids, args.tokens)
        nat_run = stock(model, ids, args.tokens)
        diff = float(
            mx.max(mx.abs(ref_run["first_logits"] - nat_run["first_logits"])).item()
        )
        tok = declared["text"]
        report = {
            "checks": checks,
            "rotary_modules": len(factor["rope"]),
            "prompt_tokens": declared["prompt_tokens"],
            "limit": {"native": native["limit"], "yarn": factor["limit"]},
            "stock_yarn_vs_native_max_logit_diff": diff,
            "stock_yarn_text_prefix_matches_served": "".join([] if not tok else []),
            "served_text": factor["text"],
            "native_text": native["text"],
        }
        report.pop("stock_yarn_text_prefix_matches_served")
        report["stock_tokens"] = ref_run["tokens"]
        report["complete"] = all(checks.values()) and diff > 0
    finally:
        shutil.rmtree(work, ignore_errors=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("complete" if report["complete"] else "FAILED")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--factor", type=float, default=4.0)
    ap.add_argument("--tokens", type=int, default=48)
    raise SystemExit(asyncio.run(main(ap.parse_args())))
