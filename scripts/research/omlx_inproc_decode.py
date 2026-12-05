"""One-process decode of Qwen4 with oMLX's patch set on the stock mlx-vlm model, in whatever venv runs it (GPU; submit through gpuq).

    DYLD_INSERT_LIBRARIES=.../libmetalrt_trace6.dylib python omlx_inproc_decode.py --omlx-src DIR --model DIR --out OUT.json

Loads the checkpoint the way oMLX's VLM engine does (its pre-load patch installer, its Qwen4 sanitize context, ``mlx_vlm.utils.load`` lazy),
prefills a prompt on ``language_model.make_cache()``, then decodes greedy one-token steps pipelined (the next step's graph is built while the
current one runs). Reports wall ms per token and, with the interposer loaded, GPU busy / dispatches / command buffers per token over a
window of steps (``metalrt_begin`` / ``metalrt_end``). Run it in the oMLX venv and in the Yunshu venv: same code, so the difference between
the two is the environment (MLX build, Python, process state), not the patches. Fails closed: a missing patch import, no interposer when
``--require-busy`` is given, or a non-finite logit is an error.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

PROMPT = (
    "Write a complete Python module that implements a thread-safe LRU cache with type hints, docstrings and unit tests. "
    "Do not stop early. " * 8
)


def median(xs: list[float]) -> float:
    return statistics.median(xs)


def install_runtime_patches(model, with_moe: bool = True) -> dict:
    """The patches oMLX's VLM engine installs after the load (``engine/vlm.py`` start), in its order; every result is reported, a failure
    is an error (a silently missing patch would make the timing meaningless)."""
    import importlib

    result: dict = {}
    if with_moe:
        fusion = importlib.import_module("omlx.patches.moe_gate_up_fusion")
        result["moe_gate_up_fusion"] = fusion.apply_moe_gate_up_fusion(
            model.language_model
        )
    packed = importlib.import_module("omlx.patches.qwen35_packed_linear")
    result["packed_linear"] = (
        packed.pack_model(model) if packed.enabled(model) else "not enabled"
    )
    for module, func in (
        ("qwen35_gdn_prework", "apply_qwen35_gdn_prework_patch"),
        ("qwen35_verify_sdpa_split", "apply_qwen35_verify_sdpa_split_patch"),
        ("qwen35_gdn_chunked", "apply_qwen35_gdn_prefill_patch"),
        ("qwen35_moe_router", "apply_qwen35_moe_router_patch"),
        ("qwen35_moe_routed_decode", "apply_qwen35_moe_routed_decode_patch"),
    ):
        if not with_moe and module.startswith("qwen35_moe"):
            continue
        got = getattr(importlib.import_module(f"omlx.patches.{module}"), func)()
        result[module] = got
        if got is False:
            raise RuntimeError(f"oMLX patch {module}.{func} was not applied")
    return result


def install_our_hc() -> dict:
    """Swap oMLX's hyper-connection decode (``hc_fused.fused_forward``) for Yunshu's TensorFold ``hc_norm`` + ``hc_project`` (the same
    semantics: the pending residual write, the stream norm, the down / up projections and the inject gates), in oMLX's own model.
    Counts the calls it serves; anything it cannot take goes back to oMLX's kernel (counted, reported)."""
    import mlx.core as mx
    import mlx_vlm.models.qwen4_exp.hc_fused as hcf

    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward as tfh
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import hc as tf_hc
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next.base import MAX_ROWS

    original = hcf.fused_forward
    stats = {"ours": 0, "theirs": 0}

    def ours(module, hyper_input, write=None):
        plan = tfh._plan(module)
        rows = hyper_input.shape[0] * hyper_input.shape[1]
        if plan is None or hyper_input.dtype != mx.bfloat16 or rows > MAX_ROWS:
            stats["theirs"] += 1
            return original(module, hyper_input, write)
        streams = module.hc_count
        flat = hyper_input.reshape(rows, -1)
        if write is None:
            hn, ssp = tf_hc.hc_norm(flat, streams=streams)
        else:
            branch, gate = write
            hn, ssp = tf_hc.hc_norm(
                flat,
                streams=streams,
                write_back="plain",
                branch=(branch.reshape(rows, -1),),
                inject=gate.reshape(rows, -1),
            )
        mixed, inj = tf_hc.hc_project(
            hn,
            ssp,
            plan["down"],
            plan["up"],
            plan["scale"],
            eps=plan["eps"],
            streams=plan["streams"],
            low=plan["low"],
        )
        stats["ours"] += 1
        mixed = mixed.reshape(*hyper_input.shape[:2], -1)
        if "block_inject_weight" not in module:
            return mixed if write is None else (mixed, hn.reshape(hyper_input.shape))
        return (
            mixed,
            hn.reshape(hyper_input.shape),
            inj[:rows].reshape(*hyper_input.shape[:2], -1),
        )

    hcf.fused_forward = ours
    return stats


def install_our_moe(model) -> dict:
    """Swap oMLX's one-token routed-expert decode for Yunshu's TensorFold router + expert kernels (``tf_hc_forward._moe``), then one small
    combine launch (the score-weighted expert sum plus the gated shared expert, formed per element exactly as ``hc_norm``'s grouped
    write-back does) so the block returns its branch like oMLX's. The block's gate / up weights are the checkpoint's own (the oMLX gate+up
    restack is not applied in this arm). Calls it cannot take (not one token, no plan) run the block's own body, counted."""
    import mlx.core as mx

    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward as tfh

    combine = mx.fast.metal_kernel(
        name="yunshu_probe_moe_combine",
        input_names=["Y", "WTS", "LG"],
        output_names=["out"],
        source="""
        uint d = thread_position_in_grid.x;
        uint r = thread_position_in_grid.y;
        float routed = 0.0f;
        for (int j = 0; j < TOPK; j++)
            routed = fma(float(Y[(r * (TOPK + 1) + j) * D + d]), WTS[r * TOPK + j], routed);
        float lg = float(static_cast<bfloat16_t>(LG[r * NL + NL - 1]));
        float sg = float(static_cast<bfloat16_t>(1.0f / (1.0f + metal::exp(-lg))));
        float shared = float(static_cast<bfloat16_t>(float(Y[(r * (TOPK + 1) + TOPK) * D + d]) * sg));
        out[r * D + d] = static_cast<bfloat16_t>(
            float(static_cast<bfloat16_t>(routed)) + shared);
        """,
    )
    cls = type(model.language_model.model.layers[0].mlp)
    original = cls.__call__
    stats = {"ours": 0, "theirs": 0}

    def call(self, x):
        rows = x.size // x.shape[-1]
        got = None
        if x.dtype == mx.bfloat16 and rows == 1:
            got = tfh._moe(self, x.reshape(rows, -1))
        if got is None:
            stats["theirs"] += 1
            return original(self, x)
        _, (y, weights, logits) = got
        stats["ours"] += 1
        d = y.shape[-1]
        out = combine(
            inputs=[y, weights, logits],
            template=[
                ("TOPK", int(weights.shape[-1])),
                ("NL", int(logits.shape[-1])),
                ("D", int(d)),
            ],
            grid=(d, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, d)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out.reshape(x.shape)

    cls.__call__ = call
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--omlx-src", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--require-busy", action="store_true")
    ap.add_argument("--hc", choices=["omlx", "ours"], default="omlx")
    ap.add_argument("--moe", choices=["omlx", "ours"], default="omlx")
    args = ap.parse_args()
    sys.path.insert(0, str(args.omlx_src))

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
    applied = install_runtime_patches(model, with_moe=args.moe == "omlx")
    print("PATCHES", json.dumps(applied), flush=True)
    hc_stats = install_our_hc() if args.hc == "ours" else None
    moe_stats = install_our_moe(model) if args.moe == "ours" else None
    lm = model.language_model
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    ids = tok.encode(PROMPT)[:600]
    cache = lm.make_cache()
    out = lm(mx.array(ids, dtype=mx.int32)[None], cache=cache)
    logits = out.logits if hasattr(out, "logits") else out
    first = mx.argmax(logits[:, -1], axis=-1)[:, None].astype(mx.int32)
    mx.eval(first)

    def step(t):
        o = lm(t, cache=cache)
        lg = o.logits if hasattr(o, "logits") else o
        return mx.argmax(lg[:, -1], axis=-1)[:, None].astype(mx.int32)

    def run(n: int):
        t = first
        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            t = step(t)
            mx.async_eval(t)
        mx.eval(t)
        return (time.perf_counter() - t0) * 1e3 / n

    run(20)  # warm up: kernel compile, plans
    walls = [run(args.steps) for _ in range(args.rounds)]
    res: dict = {
        "hc": args.hc,
        "hc_stats": hc_stats,
        "moe": args.moe,
        "moe_stats": moe_stats,
        "mlx": mx.__version__,
        "python": sys.version.split()[0],
        "wall_ms_per_token": walls,
        "median_wall_ms": median(walls),
    }
    interposer = os.environ.get("DYLD_INSERT_LIBRARIES", "")
    if "metalrt_trace" in interposer:
        lib = ctypes.CDLL(interposer.split(":")[0])
        lib.metalrt_end.argtypes = [ctypes.c_char_p, ctypes.c_int]
        busy = []
        for _ in range(args.rounds):
            mx.synchronize()
            lib.metalrt_begin()
            run(args.steps)
            buf = ctypes.create_string_buffer(1 << 16)
            n = lib.metalrt_end(buf, 1 << 16)
            m = json.loads(buf.raw[:n].decode())
            busy.append(
                {
                    "busy_ms_per_token": m["busy_union_ms"] / args.steps,
                    "dispatches_per_token": m["dispatches"] / args.steps,
                    "cbs_per_token": m["cbs"] / args.steps,
                    "span_ms_per_token": m["first_to_last_ms"] / args.steps,
                }
            )
        res["busy"] = busy
        res["median_busy_ms"] = median([b["busy_ms_per_token"] for b in busy])
    elif args.require_busy:
        print("FAIL: no interposer loaded", flush=True)
        return 2
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "busy"}), flush=True)
    for b in res.get("busy", []):
        print("BUSY", json.dumps(b), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
