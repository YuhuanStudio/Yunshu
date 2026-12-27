"""Separate reference adoption from the extra final prefill pass (run via m3run / gpuq).

One model load, four arms, no HTTP server. ``reference-copy`` keeps the reference
checkpoint plan but forces a restore clone. ``inline-control`` temporarily allows
the existing inline-copy path on a reference-only request: diagnostic only.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--reverse", action="store_true", help="arms last to first")
    args = parser.parse_args()
    import mlx.core as mx
    from tests.unit import test_background_pause_real_model as support

    from yunshu_engine import engagement, settings
    from yunshu_engine.apc_manager import YunshuAPCManager
    from yunshu_engine.round_driver.driver import RoundDriver

    logging.basicConfig(level=logging.INFO)
    support.TOKENS = 16
    settings.set_override("YUNSHU_APC_DISK", False)
    settings.set_override("YUNSHU_APC_MEMORY_GB", 16)
    settings.set_override("YUNSHU_NEXT_TURN_PREFILL", "off")
    real_inline = RoundDriver._plan_inline
    real_adopt = YunshuAPCManager._try_adopt_exact_entry
    arm = ""

    def adopt(manager, *args, **kwargs):
        if arm == "reference-copy":
            return None
        return real_adopt(manager, *args, **kwargs)

    def plan(driver, row):
        reference_only = row.req.reference_only
        if arm == "inline-control":
            row.req.reference_only = False
        try:
            result = real_inline(driver, row)
            print(
                "B149 plan "
                + json.dumps(
                    dict(
                        arm=arm,
                        split=driver.plan_split,
                        inline=row.inline_at,
                        reference_only=reference_only,
                        hit=row.hit,
                        final=max(row.ckpts, default=0),
                        ids=len(row.req.ids),
                    )
                ),
                flush=True,
            )
            return result
        finally:
            row.req.reference_only = reference_only

    def work(runner, tokenizer):
        nonlocal arm
        ids, tail = support._prompts(tokenizer, args.context)
        results = []
        arms = ("copy", "reference", "reference-copy", "inline-control")
        for arm in reversed(arms) if args.reverse else arms:
            support._forget_everything(runner)
            settings.set_override(
                "YUNSHU_APC_REFERENCE_MIN_GB", 4 if arm == "copy" else 1e-9
            )
            prompt = list(ids)
            for turn in range(args.turns + 1):
                before = (
                    engagement.snapshot().get("apc_lookup_adopted", {}).get("count", 0)
                )
                job = support._job(runner, prompt, -1)
                start = time.perf_counter()
                for _ in range(5000):
                    runner._drive_slice(resubmit=False)
                    if job.stats.generated:
                        break
                else:
                    raise AssertionError("no first token")
                first = (job.stats.t_first - start) * 1000
                # The rest of the slice can publish after _emit handed the first
                # token out. It is not part of TTFT; report it separately.
                slice_ms = (time.perf_counter() - start) * 1000
                support._drive(runner, job)
                tokens = support._tokens(job)
                mx.synchronize()
                lookup = runner.apc_manager.lookups[-1]
                result = dict(
                    arm=arm,
                    turn=turn,
                    ids=len(prompt),
                    hit=job.stats.cached_tokens,
                    lookup_ms=lookup.ms,
                    first_ms=round(first, 2),
                    slice_ms=round(slice_ms, 2),
                    adopted=engagement.snapshot()
                    .get("apc_lookup_adopted", {})
                    .get("count", 0)
                    - before,
                )
                results.append(result)
                print("B149 " + json.dumps(result), flush=True)
                prompt += tokens + tail[:72]
        for name in ("copy", "reference", "reference-copy", "inline-control"):
            rows = [r for r in results if r["arm"] == name and r["turn"]]
            print(
                "B149 median "
                + json.dumps(
                    dict(
                        arm=name,
                        first_ms=statistics.median(r["first_ms"] for r in rows),
                        lookup_ms=statistics.median(r["lookup_ms"] for r in rows),
                    )
                ),
                flush=True,
            )

    with (
        patch.object(RoundDriver, "_plan_inline", plan),
        patch.object(YunshuAPCManager, "_try_adopt_exact_entry", adopt),
    ):
        support._with_engine(args.model, work)
    print("B149 complete", flush=True)


if __name__ == "__main__":
    main()
