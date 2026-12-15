"""Flash-Next MTP decode round: Metal dispatches per round by model location and by kernel name.

Run through gpuq with the metalrt interposer loaded (DYLD_INSERT_LIBRARIES=.../libmetalrt_trace2.dylib).
The round is made synchronous: every stage boundary evaluates what the stage produced and charges the
interposer's dispatch count since the previous boundary to the stage's tag (layer kind + op). Python glue
(reshape / concat / mask / rope between the wrapped calls) shows up as ``glue>`` tags. In one extra round
every segment is captured and replayed (``metalrt_profile``) to name the kernels and give their GPU time;
that replay mutates live buffers, so the request ends there (a profiling run, never a speed number).

  fn_dispatch_census.py --model PACK --ctx 1024 --out census.json
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import time
from collections import defaultdict
from pathlib import Path

TEXT = (
    "The lighthouse stood at the edge of the cliff, its white tower weathered by a hundred winters. "
    "Every evening the keeper climbed the spiral stairs, trimmed the wick, and watched the ships pass "
    "far below. In the morning he wrote the weather in a worn ledger, noting the wind, the tide, and "
    "the color of the sky. "
)


class Census:
    def __init__(self, lm, lib, rounds: int):
        self.lm = lm
        self.lib = lib
        self.rounds = rounds
        self.on = False
        self.names = False
        self.round = 0
        self.layer = 0
        self.proj = 0
        self.counts: dict[str, int] = defaultdict(int)
        self.named_counts: dict[str, int] = defaultdict(int)
        self.kernels: dict[str, dict[str, list[float]]] = defaultdict(dict)
        self.done = False
        lib.metalrt_cap_end.restype = ctypes.c_int
        lib.metalrt_profile.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.metalrt_profile.restype = ctypes.c_int

    def kind(self) -> str:
        layers = self.lm.model.layers
        if self.layer >= len(layers):
            return "tail"
        return "GDN" if layers[self.layer].is_linear else "ATTN"

    def boundary(self, tag: str, tree) -> None:
        import mlx.core as mx
        from mlx.utils import tree_flatten

        arrays = [a for _, a in tree_flatten(tree) if isinstance(a, mx.array)]
        if arrays:
            mx.eval(*arrays)
        mx.synchronize()
        if self.names:
            n = self.lib.metalrt_cap_end()
            buf = ctypes.create_string_buffer(1 << 18)
            m = self.lib.metalrt_profile(400, buf, 1 << 18)
            info = json.loads(buf.raw[:m].decode())
            self.named_counts[tag] += n
            for t in info.get("top", []):
                slot = self.kernels[tag].setdefault(t["name"], [0, 0.0])
                slot[0] += t["count"]
                slot[1] += t["total_us"]
            self.lib.metalrt_cap_begin()
        else:
            from yunshu_engine import gpu_window

            self.counts[tag] += gpu_window.stage_end()


def install(C: Census) -> None:
    from yunshu_engine.arch.qwen4 import flashnext as fn
    from yunshu_engine.arch.qwen4.family import qwen4_first_module
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import hc as tf_hc
    from yunshu_engine.blocks.mlp import DenseMLP, RoutedMoE
    from yunshu_engine.round_driver import driver as drv

    orig_forward = fn.FlashNextBatch.forward

    def fwd(self, lens, tokens):
        if not C.on or C.done:
            return orig_forward(self, lens, tokens)
        C.layer = 0
        C.proj = 0
        C.round += 1
        if C.round == C.rounds + 1:
            C.names = True  # one extra round names its kernels
        elif C.round > C.rounds + 1:
            C.on = False
            C.done = True
            return orig_forward(self, lens, tokens)
        C.boundary("pre.forward(glue before the verify window)", (tokens,))
        if C.names:
            C.lib.metalrt_cap_begin()
        out = orig_forward(self, lens, tokens)
        C.layer = len(C.lm.model.layers)
        C.boundary("post.forward(final hc_norm, concat)", out)
        return out

    fn.FlashNextBatch.forward = fwd

    def plain(owner, name, label):
        orig = getattr(owner, name)

        def w(self, *a, **k):
            if not C.on or C.done:
                return orig(self, *a, **k)
            C.boundary(f"pre.{label}(glue)", (a, k))
            out = orig(self, *a, **k)
            C.boundary(label, out)
            return out

        setattr(owner, name, w)

    plain(drv.RoundDriver, "_draw", "draw(logits+sample)")
    plain(drv.RoundDriver, "_draft", "mtp.next_draft")
    plain(fn.FlashNextHead, "absorb_window", "mtp.absorb_window(early head)")
    plain(fn.FlashNextBatch, "commit", "commit(kv/gdn rollback)")

    def layer_end():
        C.layer += 1
        C.proj = 0

    orig_norm, orig_proj = tf_hc.hc_norm, tf_hc.hc_project

    def norm(h, **kw):
        if not C.on or C.done:
            return orig_norm(h, **kw)
        tag = f"hc_norm[{kw.get('write_back', 'none')}]"
        C.boundary(f"{C.kind()}.glue>{tag}", (h, kw))
        out = orig_norm(h, **kw)
        C.boundary(f"{C.kind()}.{tag}", out)
        return out

    def proj(*a, **kw):
        if not C.on or C.done:
            return orig_proj(*a, **kw)
        tag = f"hc_project[{'attn' if C.proj == 0 else 'mlp'}]"
        C.proj += 1
        C.boundary(f"{C.kind()}.glue>{tag}", (a, kw))
        out = orig_proj(*a, **kw)
        C.boundary(f"{C.kind()}.{tag}", out)
        return out

    tf_hc.hc_norm, tf_hc.hc_project = norm, proj

    def wrap(owner, name, tag, after=None, entry=True):
        orig = getattr(owner, name)

        def w(*a, **k):
            if not C.on or C.done:
                return orig(*a, **k)
            if entry:
                C.boundary(f"{C.kind()}.glue>{tag}", (a, k))
            out = orig(*a, **k)
            C.boundary(f"{C.kind()}.{tag}", out)
            if after:
                after()
            return out

        setattr(owner, name, w)

    fwdobj = qwen4_first_module("language")._QWEN4_BATCH_INVARIANT_FORWARD
    for name, tag in (
        ("_gated_delta_rows", "gdn_mixer"),
        ("_gated_delta", "gdn_mixer"),
        ("_qsa_attention", "attn_mixer"),
        ("_ple", "ple"),
    ):
        if hasattr(fwdobj, name):
            wrap(fwdobj, name, tag)
    # attention internals (nested inside attn_mixer: the inner boundaries split it)
    from mlx_vlm.models.qwen3_5 import language as q35
    from mlx_vlm.models.qwen4_exp import language as q4

    # exit-only boundaries: a tag is everything evaluated since the previous boundary up to that op's output
    subs = [
        (
            q4.Qwen4ExpQSAIndexer,
            "select_from_projected",
            "attn.upto_indexer_select(proj,norm,rope,scores,topk)",
        ),
        (q4.Qwen4ExpRMSNorm, "__call__", "attn.rmsnorm"),
        (
            q35.Qwen3_5Attention,
            "_prepare_projected_qkv",
            "attn.upto_prepare_qkv(split,norms,rope,cache)",
        ),
        (q4.QSAKVCache, "update_and_fetch", "attn.cache_update_and_fetch"),
        (q4.QSAKVCache, "update_indexer", "attn.cache_update_indexer"),
        (q4, "dispatch_qsa_attention", "attn.sparse_dispatch(sort,kernel)"),
        (fwdobj, "_linears", "attn.linears(qkv)"),
        (fwdobj, "_linear", "attn.linear(index_proj|o_proj)"),
    ]
    rot = getattr(q35, "Qwen3_5RotaryEmbedding", None)
    if rot is not None:
        subs.append((rot, "apply_rotary", "attn.rope"))
    for owner, name, tag in subs:
        if hasattr(owner, name):
            wrap(owner, name, tag, entry=False)
    for cls in (RoutedMoE, DenseMLP):
        wrap(cls, "fused", "moe.fused", after=layer_end)
        wrap(cls, "verified", "moe.verified_fallback")


async def run(args) -> int:
    from yunshu_engine import gpu_window, settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    lib = gpu_window._lib()
    if lib is None or not hasattr(lib, "metalrt_profile"):
        raise SystemExit("start with DYLD_INSERT_LIBRARIES=libmetalrt_trace2.dylib")
    settings.set_override("YUNSHU_DRAFT", args.draft)
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    engine = Engine(str(args.model), EngineConfig(prefill_step_size=2048))
    await engine.start()
    census = Census(engine._model.language_model, lib, args.rounds)
    install(census)
    tok = engine._processor.tokenizer
    ids = tok.encode(TEXT * (args.ctx // 40 + 1))[: args.ctx]
    prompt = tok.decode(ids)

    async def go(max_tokens, mark):
        n = 0
        async for _ in engine.generate_stream(
            messages=[
                {"role": "user", "content": prompt + "\nContinue the story at length."}
            ],
            max_tokens=max_tokens,
            temperature=0,
            enable_thinking=False,
        ):
            n += 1
            if mark and n == mark:
                gpu_window.stage_begin()
                census.on = True
            if census.done:
                break
        return n

    await go(48, 0)  # warm kernels
    await go(args.rounds * 8 + 160, 40)
    out = {
        "ctx": args.ctx,
        "rounds": args.rounds,
        "done": census.done,
        "dispatches_per_round_by_tag": {
            t: round(n / args.rounds, 1)
            for t, n in sorted(census.counts.items(), key=lambda kv: -kv[1])
        },
        "named_round_dispatches_by_tag": dict(census.named_counts),
        "named_round_kernels": {
            t: {
                k: {"count": v[0], "us": round(v[1], 1)}
                for k, v in sorted(ks.items(), key=lambda kv: -kv[1][1])
            }
            for t, ks in census.kernels.items()
        },
    }
    out["total_per_round"] = round(sum(census.counts.values()) / args.rounds, 1)
    args.out.write_text(json.dumps(out, indent=1))
    print(
        json.dumps(
            {
                "total_per_round": out["total_per_round"],
                "done": census.done,
                "complete": census.done,
            }
        )
    )
    return 0 if census.done else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument(
        "--draft",
        default="mtp",
        help="YUNSHU_DRAFT of the census (off: plain decode steps)",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t = time.time()
    rc = asyncio.run(run(args))
    print("wall_s", round(time.time() - t, 1))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
