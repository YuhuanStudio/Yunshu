"""APC restore == cold, piece by piece, in one process (no server).

Loads a checkpoint through the engine (split prefill as the server installs it), takes a 1500-token prompt of the
solo/burst test (conc_probe.body, salt 200+i), and compares:

  A   cold prefill [0,CUT) with the production plan
  A2  a second cold prefill of the same span (control: must equal A bit for bit)
  R   A stored through the real YunshuAPCManager (store_exact_cache) and restored (lookup_exact_cache)
  then the tail [CUT,n) on A (cold) and on R (hit): logits and every cache piece.

Every cache component is flattened to named native arrays (keys/values up to the offset, recurrent states, pooled rows,
pending window); the first differing name is the root cause. Exits 1 when R != A or the tail differs.

usage: apc_restore_bits.py --model DIR [--n 1500] [--salts 204,205] [--cut 1472] [--routed-split] [--json OUT]
(goes through gpuq: the real checkpoint runs on the M5)
"""

from __future__ import annotations

import argparse
import json
import sys


def leaves(cache, path: str = "") -> list[tuple[str, object]]:
    """Named native arrays of one cache entry (a composite recurses); K/V rows are cut at the offset."""
    import mlx.core as mx

    out: list[tuple[str, object]] = []
    parts = getattr(cache, "caches", None)
    if parts is not None and not hasattr(cache, "keys"):
        for i, c in enumerate(parts):
            out += leaves(c, f"{path}.{i}")
        return out
    name = f"{path}:{type(cache).__name__}"
    keys, values = getattr(cache, "keys", None), getattr(cache, "values", None)
    offset = getattr(cache, "offset", None)
    if isinstance(keys, mx.array) and isinstance(values, mx.array):
        end = min(int(offset), int(keys.shape[-2])) if offset is not None else None
        out.append((name + ".keys", keys[..., :end, :] if end else keys))
        out.append((name + ".values", values[..., :end, :] if end else values))
        out.append((name + ".offset", mx.array([int(offset or 0)])))
        return out
    for attr in ("cache", "pooled", "buf_kv", "buf_gate"):
        v = getattr(cache, attr, None)
        if attr in ("buf_kv", "buf_gate") and v is not None:
            v = v[:, : int(getattr(cache, "remainder", 0))]
        if isinstance(v, mx.array):
            out.append((f"{name}.{attr}", v))
        elif isinstance(v, (list, tuple)):
            for j, x in enumerate(v):
                if isinstance(x, mx.array):
                    out.append((f"{name}.{attr}[{j}]", x))
    for attr in ("remainder", "ratio"):
        v = getattr(cache, attr, None)
        if isinstance(v, int):
            out.append((f"{name}.{attr}", mx.array([v])))
    return out


def diff(a: list, b: list) -> list[str]:
    """Names (in order) of the pieces that differ between two caches' leaves; structure mismatches count."""
    import mlx.core as mx

    la = [(n, x) for i, c in enumerate(a) for n, x in leaves(c, str(i))]
    lb = [(n, x) for i, c in enumerate(b) for n, x in leaves(c, str(i))]
    bad = []
    if [n for n, _ in la] != [n for n, _ in lb]:
        bad.append("structure: " + str(len(la)) + " vs " + str(len(lb)))
    for (n, x), (_, y) in zip(la, lb, strict=False):
        if x.shape != y.shape or x.dtype != y.dtype or not bool(mx.array_equal(x, y)):
            bad.append(n)
    return bad


def prompt_ids(tok, model: str, salt: int, n: int):
    sys.path.insert(0, __import__("os").path.dirname(__file__))
    import conc_probe

    body = conc_probe.body(model, salt, 8, None, True, n, tok)
    return tok.apply_chat_template(
        body["messages"], add_generation_prompt=True, tokenize=True
    )


def mlinear_check(
    lm, sizes=(1, 8, 28, 63, 64, 100, 128, 256, 512, 1024, 1472, 1500, 2048)
):
    """Row invariance of the MLA projections (embed_q / unembed_out) in every layout: the rows of an M-row call against
    the same rows of a 2048-row call. Returns {layout: [M that differ]}."""
    import mlx.core as mx

    out, seen = {}, set()
    for li, layer in enumerate(lm.layers):
        attn = getattr(layer, "self_attn", None)
        for name, transpose in (("embed_q", False), ("unembed_out", True)):
            mod = getattr(attn, name, None)
            if mod is None:
                continue
            w = mod["weight"]
            key = f"{type(mod).__name__}.{name} w{tuple(w.shape)} bits={getattr(mod, 'bits', None)}"
            if key in seen:
                continue
            seen.add(key)
            k = (
                int(mod["scales"].shape[-1]) * int(mod.group_size)
                if getattr(mod, "group_size", None)
                else int(w.shape[-1])
            )
            if (
                name == "embed_q"
            ):  # transpose=False: x [.., 1, L, out_dim] -> [.., H, L, in_dim]
                k = int(w.shape[-2])
            mx.random.seed(li)
            x = mx.random.normal((1, 1, max(sizes), k)).astype(mx.bfloat16)
            ref = mod(x, transpose=transpose)
            mx.eval(ref)
            bad = []
            for m in sizes:
                got = mod(x[:, :, :m], transpose=transpose)
                mx.eval(got)
                if not bool(mx.array_equal(got, ref[:, :, :m])):
                    bad.append(m)
            out[f"L{li} {key}"] = bad
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--salts", default="204,205")
    ap.add_argument("--cut", type=int, default=1472)
    ap.add_argument("--routed-split", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    import mlx.core as mx
    from mlx_vlm.models.cache import make_prompt_cache

    from yunshu_engine import settings
    from yunshu_engine.apc_manager import YunshuAPCManager
    from yunshu_engine.engine import Engine as VLMEngine
    from yunshu_engine.kernels import gdn_prefill
    from yunshu_engine.round_driver.generic import apc_view

    settings.set_override("YUNSHU_SPLIT_ROUTED", bool(a.routed_split))
    engine = VLMEngine(a.model)
    engine.load()
    lm = engine._model.language_model
    print("split: " + str(getattr(lm, "_yunshu_split_generic", None)), flush=True)
    print("mlinear row invariance: " + json.dumps(mlinear_check(lm)), flush=True)

    def prefill(cache, ids, spans, at=0):
        logits = None
        for end in spans:
            with gdn_prefill.prefill_scope(True):
                out = lm(mx.array(ids[at:end])[None], cache=cache)
                logits = out.logits if hasattr(out, "logits") else out
                mx.eval(logits)
            at = end
        mx.eval([x for c in cache for _, x in leaves(c)])
        return logits[:, -1, :]

    mgr = YunshuAPCManager(
        num_blocks=512,
        block_size=16,
        overrides={"memory_max_gb": 8},
        prefill_alignment=64,
    )
    report, rc = {}, 0
    for salt in [int(s) for s in a.salts.split(",")]:
        ids = list(prompt_ids(engine._tokenizer, a.model, salt, a.n))
        print(f"salt {salt}: {len(ids)} tokens", flush=True)
        A = make_prompt_cache(lm)
        prefill(A, ids, [a.cut])
        A2 = make_prompt_cache(lm)
        prefill(A2, ids, [a.cut])
        res = {"control_A_vs_A2": diff(A, A2)}
        stored = apc_view(
            A, (-1,)
        )  # what the round driver stores: the prefill-only slot empty
        assert mgr.store_exact_cache(ids[: a.cut], stored, extra_hash=0), (
            "store declined"
        )
        R, n = mgr.lookup_exact_cache(ids, extra_hash=0)
        res["hit_tokens"] = n
        res["restore_vs_A2"] = diff(apc_view(A2, (-1,)), R) if R else ["no hit"]
        C = make_prompt_cache(lm)
        cold = prefill(C, ids, [a.cut, len(ids)])
        hit = prefill(R, ids, [len(ids)], at=n) if R else None
        res["tail_logits_equal"] = bool(hit is not None and mx.array_equal(cold, hit))
        res["tail_cache_diff"] = diff(C, R) if R else ["no hit"]
        print(json.dumps(res)[:1500], flush=True)
        report[salt] = res
        if (
            res["control_A_vs_A2"]
            or res["restore_vs_A2"]
            or not res["tail_logits_equal"]
        ):
            rc = 1
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1)
    print("complete: true", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
