"""MODM M-9 step 2 gate: load one real model through the engine's own loader and fail when the layer plan disagrees with the
installed prefill kernels (fallback ``plan_alignment_mismatch``) or cannot be built (``plan_build_failed``).

usage: modm_plan_check.py --model DIR     exit 0 = no plan fallback, 1 = a plan fallback was counted, 2 = load failed
"""

from __future__ import annotations

import argparse
import os
import sys

PLAN_FALLBACKS = ("plan_alignment_mismatch", "plan_build_failed")


def verdict(counts: dict) -> tuple[int, str]:
    bad = {k: counts[k] for k in PLAN_FALLBACKS if k in counts}
    if bad:
        return 1, "FAIL " + "; ".join(
            f"{k}: {v.get('first', '')}" for k, v in bad.items()
        )
    return 0, "PASS no plan fallback counted"


def verdict_plan(plan_built: bool, derived: int, installed: int) -> tuple[int, str]:
    """The check's own plan build (it does not depend on the engine reaching its prefix-cache setup)."""
    if not plan_built:
        return 1, "FAIL no plan was built"
    if derived != installed:
        return 1, f"FAIL derived alignment {derived} != installed kernels {installed}"
    return 0, f"PASS derived alignment {derived} == installed kernels {installed}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    import logging

    logging.basicConfig(level=logging.INFO)
    try:
        from yunshu_engine import fallbacks
        from yunshu_engine.engine import Engine

        fallbacks.reset()
        engine = Engine(a.model)
        engine.load()
    except Exception as exc:
        print(f"LOAD FAILED {type(exc).__name__}: {exc}", flush=True)
        return 2
    counts = fallbacks.counts()
    print("fallback counters:", counts, flush=True)
    rc, text = verdict(counts)
    try:
        from yunshu_engine.arch import plan_build

        installed = 64 if engine._split_prefill else 0
        plan, derived = plan_build.plan_for_engine(
            engine._model.language_model, split_installed=bool(installed)
        )
        print(f"plan layers={len(plan.layers)} {plan.summary()}", flush=True)
        prc, ptext = verdict_plan(len(plan.layers) > 0, derived, installed)
    except Exception as exc:
        prc, ptext = 1, f"FAIL plan build raised {type(exc).__name__}: {exc}"
    print(ptext, flush=True)
    rc = rc or prc
    print(f"[{os.path.basename(a.model.rstrip('/'))}] {text}", flush=True)
    return rc


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)  # no worker thread outlives the job
