#!/usr/bin/env python3
"""SPEC-191 finite-check A/B on one tiny dense checkpoint with a serving-sized vocabulary.

Run only through gpuq --priority -3 --quiet. This isolates the check's cost;
real checkpoint quality gates are prepared separately and are not run here.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import mlx.core as mx
from mlx_vlm.models import llama
from tests.support.driver_layers import layer

from yunshu_engine.round_driver import driver as drv

mx.set_default_device(mx.gpu)
mx.random.seed(191)
model = llama.Model(
    llama.ModelConfig(
        model_type="llama",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        rms_norm_eps=1e-5,
        vocab_size=152064,
        max_position_embeddings=2048,
    )
)
model.set_dtype(mx.bfloat16)
mx.eval(model.parameters())
check, safe = drv.checked_tokens, drv.safe_tokens

# Exercise the scalar normalizer invariant on Metal, not just on the CPU fallback.
from yunshu_engine.blocks.head import row_logprobs

validation = {}
for name, values, expected in (
    ("banned", [-mx.inf, 0.0, 1.0], 2),
    ("all_banned", [-mx.inf, -mx.inf, -mx.inf], -1),
    ("nan", [float("nan"), 0.0, 1.0], -1),
    ("positive_inf", [float("inf"), 0.0, 1.0], -1),
):
    norms = []
    logits = mx.array([values])
    lp = row_logprobs(logits, normalizers=norms)
    token = check(mx.array([2]), logits, normalizer=norms[0])
    mx.eval(lp, token)
    validation[name] = token.tolist()
    assert validation[name] == [expected]


def run(rows: int, enabled: bool):
    drv.checked_tokens = check if enabled else lambda tokens, logits, **kwargs: tokens
    drv.safe_tokens = safe if enabled else lambda tokens: tokens
    driver = drv.RoundDriver(
        model, layer=layer("dense", model.language_model), chunk=256, stop_tokens=set()
    )
    for row in range(rows):
        ids = [1 + (i * 7 + row) % 60 for i in range(256)]
        embeds = model.language_model.model.embed_tokens(mx.array(ids))[None]
        driver.add(
            drv.Request(
                ids,
                128,
                handle=row,
                draft=False,
                prompt_kwargs={"inputs_embeds": embeds},
            )
        )
    events, gaps, before, total = [], [], None, time.perf_counter()
    while driver.busy():
        batch = driver.step()
        now = time.perf_counter()
        if batch:
            events.extend((event.handle, event.token) for event in batch)
            if before is not None:
                gaps.append(now - before)
            before = now
            assert all(event.fault is None for event in batch)
    elapsed = time.perf_counter() - total
    return {
        "s": elapsed,
        "steady_ms": statistics.median(gaps[8:]) * 1000,
        "tokens": len(events),
        "digest": hashlib.sha256(repr(events).encode()).hexdigest(),
    }


out = {}
for rows in (1, 4):
    run(rows, False)
    run(rows, True)
    samples = {False: [], True: []}
    for repetition in range(8):
        for enabled in (False, True) if repetition % 2 == 0 else (True, False):
            samples[enabled].append(run(rows, enabled))
    assert (
        len({result["digest"] for group in samples.values() for result in group}) == 1
    )
    med = {
        str(enabled): {
            name: statistics.median(result[name] for result in group)
            for name in ("s", "steady_ms")
        }
        for enabled, group in samples.items()
    }
    med["steady_change_pct"] = 100 * (
        med["True"]["steady_ms"] / med["False"]["steady_ms"] - 1
    )
    out[str(rows)] = {"median": med, "samples": {str(k): v for k, v in samples.items()}}
print(
    json.dumps(
        {
            "complete": True,
            "normalizer_validation": validation,
            "peak_gb": mx.get_peak_memory() / 2**30,
            "results": out,
        }
    ),
    flush=True,
)
