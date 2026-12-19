#!/usr/bin/env python3
"""SPEC-64 Stage A probe: decompose the two production MLX-thread stall stacks.

Production (~/Library/Logs/Yunshu/yunshu.log, 12-18/19) logged 229 `stall:` reports
(stall_reporter: mlx-global on one stack >= 2 s). Two classes are SPEC-64's:

  30x  set_context(draft_vocab.py:217) <- _admit_driver(batch_runner.py:1231) <- _admit
       (prompt sizes at the stalls: 134K-600K tokens; the admission's own log line
        "draft vocabulary context +N ids" peaks at 2696 new ids)
  19-27x _republish_reference(driver.py:1285) <- _release <- _decode_step
       (prompt sizes 220K-643K; the neighbouring "APC flush" lines show the flush itself
        cheap — arrays copied 0 MiB on shared views — so the stall is the zeroing
        slice-assign + eval that runs BEFORE the flush)

The production logs also carry the engine's own per-turn instrumentation
(hit_stages: "turn stages: ... vocab=%.1f ... ms"): vocab stage p50 6.1 ms, p90
55.5 ms, p99 4670 ms, max 72.9 s (ids=134594), and an 850-id prompt at 8.0 s —
the tail is NOT proportional to prompt length, so the probe's job is to measure
set_context's own cost in isolation and show what the eval at draft_vocab.py:217
can wait for.

This probe measures each part:

  --part cpu   the numpy portions of DraftVocab.set_context (_text, _mostly_high,
               _high_of, _script_share, _escalate, _add's filter/sort/unique) at
               128K and 800K prompt tokens — pure host work, no GPU. The script set
               is the real cjk_ids() of the served tokenizer (built by
               tokenizer_compat.ensure_tokenizer_dir, no remote code needed).
  --part gpu   (gpuq job) two things, both with the production stack:
               1. set_context's mx side on the REAL DraftVocab the engine installs
                  (Engine load with APC off -> drafter._draft_vocab): the end-to-end
                  first call, the SECOND call with the same prompt (the every-turn
                  rescan: set_context resets _seen), and the per-part timings
                  (_text / _mostly_high / _escalate / _add numpy / mx.array+_rows
                  gather / mx.eval wait) at the production new-id counts (2696 max),
                  a CJK-heavy bound (20000) and an escalation case (mostly-high
                  prompt whose high ids are mostly CJK script ids: the 55K-row
                  script gather).
               2. _republish_reference's zeroing: KVCache-shaped arrays (per
                  full-attention layer (1, 2, pad256(T), 256), bf16) at the
                  production checkpoint sizes — the slice-assign zero
                  (kv.keys[..., prefix:end, :] = 0) + mx.eval, on EVALUATED arrays
                  (what release sees after decode) and on UNEVALUATED ones (the
                  SPEC-58b class: a slice update of a lazy array materialises the
                  whole buffer).

Outputs: the JSON given by --out + the same printed. No code under test is changed;
this is measurement only (Stage A).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from yunshu_verify import paths as host  # noqa: E402

OUTDIR = (
    ROOT / "rsi" / "s64" if (ROOT / "rsi").exists() else host.BUILD_ROOT / "rsi" / "s64"
)

MODEL_DIR = str(host.MODELS_PRIMARY / "mlx-community" / "Qwen4-35B-A3B-oQ4e-mtp")
VOCAB = 248320
KEEP = 65536  # DRAFT_VOCAB: ids searched besides the request's own
PROMPT_MIN = 16
SCRIPT_SHARE = 0.8
# Qwen4-35B-A3B-oQ4e-mtp: 40 layers, full_attention_interval 4 -> 10 full-attention
# layers carry KVCache; 2 kv heads; head_dim 256; K+V bf16 -> 20,480 bytes per token.
KV_LAYERS = 10
KV_HEADS = 2
KV_DIM = 256
KV_STEP = 256  # KVCache.step: the seq axis pads to a multiple of 256
BYTES_PER_TOKEN = 2 * KV_LAYERS * KV_HEADS * KV_DIM * 2

SIZES = (131072, 819200)  # 128K / 800K prompt tokens
PROD_NEW_IDS = 2696  # production's max "draft vocabulary context +N ids"
PROD_MED_NEW_IDS = 1954  # production's median at 200-400K prompts
CJK_HEAVY_NEW_IDS = 20000  # an upper bound for a CJK-dominant prompt
CHECKPOINT_SIZES = (
    131072,
    327680,
    655360,
    819200,
)  # production reference checkpoints 294-643K
GENERATED = 512  # tokens decoded since the checkpoint: the zeroed region


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


def _synthetic_prompt(n: int, n_high: int, script_frac: float = 0.0, seed: int = 64):
    """n token ids: n_high ids in [KEEP, VOCAB), the rest below KEEP.
    script_frac < 1: the high ids are unique (a code/ASCII session's rare tokens).
    script_frac == 1.0: the high ids are drawn from the real CJK script set WITH
    replacement — a real CJK prompt repeats its script tokens, and the script set
    (tens of thousands of unique ids) is smaller than n/2, so unique-only sampling
    could never reach the mostly-high gate at 128K+."""
    import numpy as np

    rng = np.random.default_rng(seed)
    if script_frac >= 1.0:
        script_ids = _script_ids_np()
        high = rng.choice(script_ids, size=n_high, replace=True)
    else:
        high_pool = np.arange(KEEP, VOCAB)
        ids_high: list = []
        if script_frac > 0.0:
            script_ids = _script_ids_np()
            n_script = int(n_high * script_frac)
            ids_high.append(
                rng.choice(
                    script_ids, size=min(n_script, script_ids.size), replace=False
                )
            )
        n_rest = n_high - sum(len(x) for x in ids_high)
        if n_rest > 0:
            rest_pool = np.setdiff1d(high_pool, ids_high[0]) if ids_high else high_pool
            ids_high.append(rng.choice(rest_pool, size=n_rest, replace=False))
        high = np.concatenate(ids_high) if ids_high else np.empty(0, dtype=np.int64)
    low = rng.integers(0, KEEP, size=n - n_high)
    ids = np.concatenate([low, high])
    rng.shuffle(ids)
    return ids.astype(np.int64)


def _tokenizer(model_dir: str):
    """The served tokenizer without remote code: the engine's own path
    (arch/qwen4/hooks.tokenizer_dir -> tokenizer_compat.ensure_tokenizer_dir builds a
    plain fast tokenizer from tiktoken.model once, then mlx_lm's stock loader)."""
    from mlx_lm.utils import load_tokenizer

    from yunshu_engine.arch.qwen4.tokenizer_compat import ensure_tokenizer_dir

    return load_tokenizer(Path(ensure_tokenizer_dir(model_dir)))


from functools import lru_cache


@lru_cache(maxsize=1)
def _script_ids_np():
    import numpy as np

    from yunshu_engine.draft_vocab import cjk_ids

    ids = cjk_ids(_tokenizer(MODEL_DIR), VOCAB)
    return np.asarray(ids if ids is not None else [], dtype=np.int64)


def part_cpu(model_dir: str) -> dict:
    """The numpy portions of set_context, at 128K/800K, with the real script set."""
    import numpy as np

    from yunshu_engine.draft_vocab import cjk_ids

    tok = _tokenizer(model_dir)
    script_ids = cjk_ids(tok, VOCAB)
    script_n = int(script_ids.size) if script_ids is not None else 0
    # production sets vocab.skip_ids = the media placeholder ids (batch_runner.py:1222);
    # a small frozenset — the filter cost is the np.isin over the prompt, not the set.
    skip_ids = frozenset(
        {151652, 151653, 151654, 151655, 151656, 151657, 151658, 151659}
    )

    out = {
        "script_ids_n": script_n,
        "skip_ids_n": len(skip_ids),
        "note": "ids from a synthetic agent-session shape: the rest below KEEP (code/ASCII), n_high unique ids above it",
        "sizes": {},
    }
    for n in SIZES:
        shapes = [
            (PROD_MED_NEW_IDS, 0.0, "med"),
            (PROD_NEW_IDS, 0.0, "prod"),
            (CJK_HEAVY_NEW_IDS, 0.0, "cjkheavy"),
            (int(n * 0.6), 1.0, "escalate"),  # mostly-high, high ids all CJK script
        ]
        for n_high, script_frac, tag in shapes:
            ids = _synthetic_prompt(n, n_high, script_frac)
            rec: dict = {}
            # _text: the skip filter over the whole prompt (ids_array path: list -> int32)
            token_list = ids.tolist()
            t0 = time.perf_counter()
            arr = np.asarray(token_list, dtype=np.int32)
            rec["ids_array_ms"] = _ms(t0)
            t0 = time.perf_counter()
            skip_arr = np.fromiter(skip_ids, dtype=arr.dtype)
            filtered = arr[~np.isin(arr, skip_arr)]
            rec["text_ms"] = _ms(t0)
            # _mostly_high
            t0 = time.perf_counter()
            high_count = int(np.count_nonzero((filtered >= KEEP) & (filtered < VOCAB)))
            mostly = high_count * 2 >= filtered.size
            rec["mostly_high_ms"] = _ms(t0)
            rec["mostly_high"] = mostly
            # _high_of
            t0 = time.perf_counter()
            high = filtered[(filtered >= KEEP) & (filtered < VOCAB)]
            rec["high_of_ms"] = _ms(t0)
            # _script_share (the escalate gate)
            t0 = time.perf_counter()
            share = (
                float(np.count_nonzero(np.isin(high, script_ids))) / high.size
                if script_ids is not None and high.size
                else 0.0
            )
            rec["script_share_ms"] = _ms(t0)
            rec["script_share"] = round(share, 3)
            rec["escalates"] = bool(mostly and share >= SCRIPT_SHARE)
            # _add's numpy portion: range filter, script filter, unique, seen filter
            seen: set[int] = set()
            t0 = time.perf_counter()
            sel = high[(high >= KEEP) & (high < VOCAB)]
            if rec["escalates"] and script_n:
                sel = sel[~np.isin(sel, script_ids)]
            new = [t for t in np.unique(sel).tolist() if t not in seen]
            rec["add_numpy_ms"] = _ms(t0)
            rec["n_new"] = len(new)
            out["sizes"][f"{n // 1024}K_{tag}_high{n_high}"] = rec
    return out


def part_gpu(model_dir: str) -> dict:
    """set_context's mx side on the engine's real DraftVocab + the republish zeroing."""
    import os

    # keep the probe read-only w.r.t. production: no prefix cache, no SSD tier
    os.environ.setdefault("YUNSHU_APC_MEMORY_GB", "0")
    os.environ.setdefault("YUNSHU_APC_DISK", "0")

    import mlx.core as mx
    import numpy as np

    out: dict = {}

    # ── part 1: set_context on the production vocab (full Engine load) ───────
    from yunshu_engine.engine import Engine

    t0 = time.perf_counter()
    eng = Engine(model_dir)
    eng.load()
    out["engine_load_s"] = round(time.perf_counter() - t0, 1)

    runner = getattr(eng, "_batch_runner", None)
    drafter = getattr(runner, "drafter", None)
    vocab = getattr(drafter, "_draft_vocab", None)
    if vocab is None:
        out["error"] = "no _draft_vocab on the drafter after Engine.load()"
        (OUTDIR / "probe-gpu.json").write_text(json.dumps(out, indent=1))
        return out
    head = vocab.head
    out["vocab"] = {
        "head_class": type(head).__name__,
        "quantized_rows": hasattr(head, "quantized_rows"),
        "bits": vocab.bits,
        "group_size": vocab.group_size,
        "vocab": vocab.vocab,
        "keep": vocab.keep,
        "script_ids_n": int(vocab.script_ids.size)
        if vocab.script_ids is not None
        else 0,
        "fallback": vocab.fallback is not None,
        "skip_ids_n": len(vocab.skip_ids),
    }

    cases = {}
    for n in SIZES:
        cases[f"{n // 1024}K_prod{PROD_NEW_IDS}"] = (n, PROD_NEW_IDS, 0.0)
        cases[f"{n // 1024}K_cjkheavy{CJK_HEAVY_NEW_IDS}"] = (n, CJK_HEAVY_NEW_IDS, 0.0)
        # escalation shape: 60% of the prompt above KEEP, the high ids all CJK script
        cases[f"{n // 1024}K_escalate60pct"] = (n, int(n * 0.6), 1.0)
    ctx: dict = {}
    for name, (n, n_high, script_frac) in cases.items():
        ids = _synthetic_prompt(n, n_high, script_frac)
        rec: dict = {}
        # the real end-to-end calls (production passes a fresh list per request)
        t0 = time.perf_counter()
        added1 = vocab.set_context(ids.tolist())
        rec["first_call_ms"] = _ms(t0)
        rec["added"] = added1
        t0 = time.perf_counter()
        added2 = vocab.set_context(ids.tolist())
        rec["second_call_ms"] = _ms(t0)  # the every-turn rescan
        rec["second_added"] = added2
        rec["script_after"] = bool(vocab.script)
        rec["full_after"] = bool(vocab.full)
        # per-part replica of set_context's sequence (measurement only; state is
        # rebuilt by the calls above, this pass re-runs the same code path timed)
        vocab.extra_ids = None
        vocab.extra_rows = None
        vocab._seen = set()
        vocab.full = False
        vocab.script = False
        vocab._script = (
            None  # so the replica's _escalate re-gathers the script rows (timed)
        )
        vocab._high = vocab._total = 0
        vocab._high_ids = []
        token_list = ids.tolist()
        t0 = time.perf_counter()
        text_ids = vocab._text(token_list)
        rec["text_ms"] = _ms(t0)
        t0 = time.perf_counter()
        mostly = len(text_ids) >= PROMPT_MIN and vocab._mostly_high(text_ids)
        rec["mostly_high_ms"] = _ms(t0)
        t0 = time.perf_counter()
        if mostly and vocab.fallback is not None:
            vocab._escalate(vocab._high_of(text_ids))
        rec["escalate_ms"] = _ms(t0)
        rec["escalated_to"] = (
            "full" if vocab.full else ("script" if vocab.script else "none")
        )
        if vocab.full:
            ctx[name] = rec
            continue
        arr = np.asarray(text_ids) if not isinstance(text_ids, np.ndarray) else text_ids
        t0 = time.perf_counter()
        sel = arr[(arr >= KEEP) & (arr < VOCAB)]
        if vocab.script and vocab.script_ids is not None:
            sel = sel[~np.isin(sel, vocab.script_ids)]
        new = [t for t in np.unique(sel).tolist() if t not in vocab._seen]
        rec["add_numpy_ms"] = _ms(t0)
        rec["n_new"] = len(new)
        if not new:  # the real _add returns 0 here (no gather, no eval at line 217)
            rec["gather_schedule_ms"] = 0.0
            rec["eval_wait_ms"] = 0.0
            ctx[name] = rec
            continue
        t0 = time.perf_counter()
        mid = mx.array(new, dtype=mx.uint32)
        rows = vocab._rows(mid)
        rec["gather_schedule_ms"] = _ms(t0)
        t0 = time.perf_counter()
        mx.eval(mid, *rows)
        rec["eval_wait_ms"] = _ms(t0)
        ctx[name] = rec
    out["set_context"] = ctx

    # free the engine before the big-array part
    try:
        import asyncio

        asyncio.run(eng.stop())
    except Exception:
        pass
    del eng, runner, drafter, vocab, head
    mx.clear_cache()

    out["zeroing"] = _zeroing_measurements()
    return out


def _zeroing_measurements() -> dict:
    """The release-path zeroing, before (the old zero slice-assign + eval) and after (SPEC-64:
    the moved buffers, no setitem, eval of what moved) at the production checkpoint sizes."""
    import mlx.core as mx

    zero: dict = {}
    for t in CHECKPOINT_SIZES:
        seq = ((t + KV_STEP - 1) // KV_STEP) * KV_STEP
        prefix = seq - GENERATED
        rec = {
            "per_layer_kv_mib": round(
                seq * KV_HEADS * KV_DIM * 2 * 2 / (1024 * 1024), 1
            ),
            "total_kv_mib": round(BYTES_PER_TOKEN * seq / (1024 * 1024), 1),
        }
        for pattern in (
            "evaluated",
            "unevaluated",
            "postfix_evaluated",
            "postfix_lazy",
        ):
            # KVCache-shaped K/V per full-attention layer, as release sees them
            keys = [
                mx.random.uniform(shape=(1, KV_HEADS, seq, KV_DIM)).astype(mx.bfloat16)
                for _ in range(KV_LAYERS)
            ]
            values = [
                mx.random.uniform(shape=(1, KV_HEADS, seq, KV_DIM)).astype(mx.bfloat16)
                for _ in range(KV_LAYERS)
            ]
            lazy = pattern in ("unevaluated", "postfix_lazy")
            if not lazy:
                mx.eval(*keys, *values)
            else:
                # a lazy chain (e.g. the prefill/decode writes never materialised):
                # an unevaluated same-shape op, like KVCache.update's writes before eval
                keys = [
                    k + mx.zeros((1, KV_HEADS, 1, KV_DIM), mx.bfloat16) for k in keys
                ]
                values = [
                    v + mx.zeros((1, KV_HEADS, 1, KV_DIM), mx.bfloat16) for v in values
                ]
            if pattern.startswith("postfix"):
                # SPEC-64 after: the buffers move as they are; release evals what moved
                t0 = time.perf_counter()
                mx.eval(*keys, *values)
                rec[f"{pattern}_eval_ms"] = _ms(t0)
                rec[f"{pattern}_total_ms"] = rec[f"{pattern}_eval_ms"]
            else:
                t0 = time.perf_counter()
                zeroed = []
                for k, v in zip(keys, values, strict=True):
                    k[..., prefix:, :] = 0
                    v[..., prefix:, :] = 0
                    zeroed += [k, v]
                rec[f"{pattern}_assign_ms"] = _ms(t0)
                t0 = time.perf_counter()
                mx.eval(*zeroed)
                rec[f"{pattern}_eval_ms"] = _ms(t0)
                rec[f"{pattern}_total_ms"] = round(
                    rec[f"{pattern}_assign_ms"] + rec[f"{pattern}_eval_ms"], 2
                )
            del keys, values
            mx.clear_cache()
        zero[f"{t // 1024}K"] = rec
    return zero


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("cpu", "gpu", "zero"), required=True)
    ap.add_argument("--model", default=MODEL_DIR)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import sys

    sys.path.insert(0, str(ROOT / "python"))
    if args.part == "cpu":
        fn = part_cpu
    elif args.part == "zero":
        fn = lambda model_dir: {"zeroing": _zeroing_measurements()}  # noqa: E731
    else:
        fn = part_gpu
    t0 = time.perf_counter()
    result = fn(args.model)
    result["_total_s"] = round(time.perf_counter() - t0, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
