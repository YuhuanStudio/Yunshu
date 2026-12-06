"""oMLX's Qwen4 verify window cost by width, in process (GPU; submit through gpuq; run with the oMLX venv python).

    python omlx_width_cost.py --omlx-src DIR --model DIR --out OUT.json [--widths 1,2,3,4,5,6] [--reps 30]

Loads the checkpoint with oMLX's patch set (helpers of omlx_inproc_decode.py), prefills 600 tokens, then for each width times
``language_model(tokens[1, w], cache=cache, return_hidden=True)`` (oMLX's MTP verify call; width 1 is its serial step) synchronised around (eval of the hidden state), then aborts the
speculative cache transaction. Median ms per width. Fails closed on a non-finite hidden state.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path


def median_table(samples: dict[int, list[float]]) -> dict[int, float]:
    return {w: round(statistics.median(v), 3) for w, v in sorted(samples.items())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--omlx-src", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--widths", default="1,2,3,4,5,6")
    ap.add_argument("--reps", type=int, default=30)
    args = ap.parse_args()
    sys.path.insert(0, str(args.omlx_src))
    here = Path(__file__).with_name("omlx_inproc_decode.py")
    spec = importlib.util.spec_from_file_location("omlx_inproc_decode", here)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)

    from types import SimpleNamespace

    import mlx.core as mx
    from mlx_vlm.utils import load as vlm_load
    from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load
    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    settings = SimpleNamespace(
        mtp_enabled=False,
        vlm_mtp_enabled=False,
        dflash_enabled=False,
        moe_expert_offload_enabled=False,
        moe_expert_offload_resident_fraction=0.25,
        qwen4_ple_ssd_offload=False,
        trust_remote_code=True,
    )
    maybe_apply_pre_load_patches(str(args.model), model_settings=settings, for_vlm=True)
    with _force_qwen4_exp_sanitize_on_load(args.model):
        model, processor = vlm_load(str(args.model), trust_remote_code=True, lazy=True)
    mx.eval(model.parameters())
    applied = base.install_runtime_patches(model)
    print("PATCHES", json.dumps(applied), flush=True)
    lm = model.language_model
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    ids = tok.encode(base.PROMPT)[:600]
    cache = lm.make_cache()
    out = lm(mx.array(ids, dtype=mx.int32)[None], cache=cache)
    mx.eval(out.logits if hasattr(out, "logits") else out)
    samples: dict[int, list[float]] = {}
    for w in [int(x) for x in args.widths.split(",")]:
        toks = mx.array(
            ids[200 : 200 + w], dtype=mx.int32
        )  # real text: experts overlap as in a served window
        for i in range(args.reps + 5):
            mx.synchronize()
            t = time.perf_counter()
            out = lm(toks[None], cache=cache, return_hidden=True)
            hidden, txn = out.hidden_states[0], out.gdn_states
            mx.eval(hidden)
            dt = (time.perf_counter() - t) * 1e3
            if not bool(mx.all(mx.isfinite(hidden.astype(mx.float32))).item()):
                print("FAIL: non-finite hidden", flush=True)
                return 2
            if txn is not None:
                txn.abort()
            if i >= 5:
                samples.setdefault(w, []).append(dt)
    table = median_table(samples)
    print("WIDTH_MS", json.dumps(table), flush=True)
    with open(args.out, "w") as f:
        json.dump({"width_ms": table, "patches": applied}, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
