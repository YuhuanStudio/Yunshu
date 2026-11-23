"""Localize one decode-vs-prefill logprob outlier (declp: Qwen3.8-27B, generated position 782, 1.80 nats).

Research script, report only. Run through gpuq with PYTHONPATH=<tree>/python and the main checkout's venv python:

    python scripts/research/outlier_decprefill.py --model <27B dir> --draft mtp --out result.json

Steps (one engine, settings isolated like refequiv/worker.py):
 1. decode A: ``--gen-len`` greedy tokens with logprobs (draft depth as the engine picks it, the declp cell's conditions)
 2. decode B: ``--cap-len`` tokens with the depth pinned (deterministic); ids / logprobs compared with A
 3. prefill: one prompt_logprobs forward over prompt + A's text -> the declp profile, and the delta at ``--pos``
 4. capture: rerun the prefill and a pinned decode with the norm modules tapped (input norm = layer input, post-attention norm =
    mid-layer residual, final norm in/out) for the absolute positions around ``--pos``; per-stage relative L2 / max abs of
    decode vs prefill, the first stage whose gap exceeds the neighbours' noise floor, and the lm_head logprob of each hidden.
Absolute input position a = n_prompt + g - 1 predicts generated token g.  The pure helpers (no mlx) are unit-tested.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path
from typing import Any

PROMPT = (
    "Write a very long, detailed story about a lighthouse keeper and the ships he guided over forty years. "
    "Do not stop early."
)
CHUNK = 64


# ---------------------------------------------------------------- pure helpers (numpy only)
def rel_l2(a, b) -> float:
    """||a - b|| / ||b|| (b the reference); 0 for two zero vectors."""
    import numpy as np

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    nb = float(np.linalg.norm(b))
    d = float(np.linalg.norm(a - b))
    return d / nb if nb > 0 else (0.0 if d == 0 else math.inf)


def max_abs(a, b) -> float:
    import numpy as np

    return float(
        np.max(
            np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
        )
    )


def stage_order(n_layers: int) -> list[str]:
    """Execution order of the captured stages: ``in<i>`` (layer i input), ``mid<i>`` (after its mixer), then the final norm."""
    out: list[str] = []
    for i in range(n_layers):
        out += [f"in{i}", f"mid{i}"]
    return out + ["final_in", "final_out"]


def window_positions(n0: int, width: int, targets: set[int]) -> list[tuple[int, int]]:
    """``[(flat index in the window, absolute position)]`` of a decode window starting at n0 that lie in ``targets``."""
    return [(j, n0 + j) for j in range(width) if n0 + j in targets]


def window_valid(
    n0: int, toks: list[int], gen_ids: list[int], n_prompt: int, upto: int
) -> bool:
    """A window row's hidden at index <= upto is the committed sequence's iff every window token up to it equals the
    token at that position (input at absolute position a >= n_prompt is gen[a - n_prompt]); drafts that were rejected differ."""
    for j in range(upto + 1):
        k = n0 + j - n_prompt
        if k < 0 or k >= len(gen_ids) or toks[j] != gen_ids[k]:
            return False
    return True


def summarize_calls(calls: list[dict]) -> dict:
    """What the decode tap saw (every forward, hit or not): count, widths, the n0 range and how many windows were rejected as not the committed row."""
    if not calls:
        return {"calls": 0}
    return {
        "calls": len(calls),
        "widths": sorted({int(c["width"]) for c in calls}),
        "n0_min": min(int(c["n0"]) for c in calls),
        "n0_max": max(int(c["n0"]) for c in calls),
        "hit": sum(1 for c in calls if c["hit"]),
        "invalid": sum(1 for c in calls if c.get("invalid")),
    }


def chunk_info(a: int, n_prompt: int, chunk: int = CHUNK) -> dict:
    """Where absolute position a sits against the 64-aligned GDN chunk grid (of the absolute sequence and of the generated part)."""
    return {
        "a": a,
        "a_mod": a % chunk,
        "a_plus1_mod": (a + 1) % chunk,
        "gen_index": a - n_prompt + 1,
        "gen_mod": (a - n_prompt + 1) % chunk,
        "n_prompt": n_prompt,
        "n_prompt_mod": n_prompt % chunk,
        "next_boundary": (a // chunk + 1) * chunk,
        "last_boundary": (a // chunk) * chunk,
    }


def stage_gaps(dec: dict, pre: dict, stages: list[str]) -> dict[str, dict]:
    """Per stage ``{rel_l2, max_abs}`` of one position's decode vs prefill vectors (stages missing on either side are skipped)."""
    out = {}
    for s in stages:
        if s in dec and s in pre:
            out[s] = {
                "rel_l2": rel_l2(dec[s], pre[s]),
                "max_abs": max_abs(dec[s], pre[s]),
            }
    return out


def first_excess(
    target: dict[str, dict],
    neighbours: list[dict[str, dict]],
    stages: list[str],
    factor: float = 4.0,
    floor: float = 1e-4,
) -> dict | None:
    """The first stage where the target's relative L2 exceeds ``factor`` x the worst neighbour's at that stage and ``floor``
    (None if no stage does). A neighbour missing a stage contributes nothing there; with no neighbour the floor alone decides."""
    for s in stages:
        t = target.get(s)
        if t is None:
            continue
        noise = max((n[s]["rel_l2"] for n in neighbours if s in n), default=0.0)
        if t["rel_l2"] > floor and t["rel_l2"] > factor * noise:
            return {"stage": s, "rel_l2": t["rel_l2"], "noise_max": noise}
    return None


def stage_kind(stage: str, is_linear: list[bool]) -> str:
    """Name what a stage boundary is: ``mid<i>`` ends layer i's mixer (GDN or attention), ``in<i>`` (i>0) ends layer i-1's MLP."""
    if stage.startswith("mid"):
        i = int(stage[3:])
        return f"layer {i} {'GDN' if is_linear[i] else 'full attention'} mixer"
    if stage.startswith("in"):
        i = int(stage[2:])
        return "embedding" if i == 0 else f"layer {i - 1} MLP (end of layer {i - 1})"
    return stage


def logprob_of(logits_row, token: int) -> float:
    import numpy as np

    x = np.asarray(logits_row, dtype=np.float64)
    m = float(x.max())
    return float(x[token] - m - math.log(float(np.exp(x - m).sum())))


# ---------------------------------------------------------------- engine side
class Store:
    """Taps on the model's norm modules; records the rows of the positions in ``targets`` while a decode window or a prefill span runs."""

    def __init__(self, mx, n_layers: int):
        self.mx, self.n_layers = mx, n_layers
        self.mode: str | None = None  # "dec" | "pre"
        self.idx: list[
            int
        ] = []  # flat indices of the recorded rows in the running window / span
        self.abs: list[int] = []
        self.cur: dict[str, Any] = {}
        self.dec: dict[int, dict] = {}
        self.pre: dict[int, dict] = {}
        self.spans: list[tuple[int, int]] = []
        self.dec_calls: list[dict] = []

    def tap(self, key: str, x, out=None) -> None:
        if self.mode is None or not self.idx:
            return
        import numpy as np

        mx = self.mx
        ix = mx.array(self.idx)
        rows = mx.take(x[0], ix, axis=0).astype(mx.float32)
        if out is not None:
            orow = mx.take(out[0], ix, axis=0).astype(mx.float32)
            mx.eval(rows, orow)
            self.cur["final_in"] = np.array(rows)
            self.cur["final_out"] = np.array(orow)
        else:
            mx.eval(rows)
            self.cur[key] = np.array(rows)

    def commit(self) -> None:
        dest = self.dec if self.mode == "dec" else self.pre
        for t, a in enumerate(self.abs):
            dest[a] = {k: v[t] for k, v in self.cur.items()}
        self.cur = {}


class NormTap:
    def __init__(self, orig, key: str, store: Store, final: bool = False):
        self._orig, self._key, self._store, self._final = orig, key, store, final

    def __call__(self, x):
        out = self._orig(x)
        self._store.tap(self._key, x, out if self._final else None)
        return out

    def __getattr__(self, name):
        return getattr(self._orig, name)


def install(
    lm, st: Store, targets: set[int], gen_ids: list[int], n_prompt: int
) -> dict:
    from yunshu_engine.arch.qwen35.decode_batch import DecodeBatch
    from yunshu_engine.round_driver.composed import ComposedLayer
    from yunshu_engine.round_driver.decode_set import DecodeSet

    mx = st.mx
    model = lm.model
    for i, layer in enumerate(model.layers):
        layer.input_layernorm = NormTap(layer.input_layernorm, f"in{i}", st)
        layer.post_attention_layernorm = NormTap(
            layer.post_attention_layernorm, f"mid{i}", st
        )
    model.norm = NormTap(model.norm, "final", st, final=True)
    state = {"armed": None}  # None | "dec" | "pre"

    def make_fwd(orig_fwd):
        def fwd(self, lens, tokens):
            if state["armed"] != "dec":
                return orig_fwd(self, lens, tokens)
            n0 = [r.n for r in self.rows]
            if len(lens) != 1:
                raise RuntimeError("capture expects a single decode row")
            cand = window_positions(n0[0], lens[0], targets)
            st.dec_calls.append({"n0": n0[0], "width": int(lens[0]), "hit": len(cand)})
            if not cand:
                return orig_fwd(self, lens, tokens)
            mx.eval(tokens)
            toks = tokens.tolist()
            keep = [
                (j, a)
                for j, a in cand
                if window_valid(n0[0], toks, gen_ids, n_prompt, j)
            ]
            if not keep:
                st.dec_calls[-1]["invalid"] = True
                return orig_fwd(self, lens, tokens)
            st.mode, st.idx, st.abs, st.cur = (
                "dec",
                [j for j, _ in keep],
                [a for _, a in keep],
                {},
            )
            try:
                out = orig_fwd(self, lens, tokens)
                mx.eval(out)
                st.commit()
            finally:
                st.mode, st.idx = None, []
            return out

        return fwd

    def batch_classes(base):
        for c in base.__subclasses__():
            yield c
            yield from batch_classes(c)

    patched = []
    for cls in [DecodeBatch, *batch_classes(DecodeSet)]:
        if "forward" in cls.__dict__:
            cls.forward = make_fwd(cls.forward)  # type: ignore[method-assign]
            patched.append(cls.__name__)
    state["patched_batches"] = patched

    # Draft off still decodes on the DFlash batch (plain-verify windows through packed_verify.forward), not DecodeBatch.forward:
    # tap that call (one window: the row's cache offset is the window's first absolute position).
    from yunshu_engine.arch.qwen35 import dflash as dflash_mod

    orig_pv = dflash_mod.forward

    def pv_forward(lm_, windows, capture_ids=(), *, verifier):
        if state["armed"] != "dec" or len(windows) != 1:
            return orig_pv(lm_, windows, capture_ids, verifier=verifier)
        w = windows[0]
        n0 = max(int(getattr(c, "offset", 0) or 0) for c in w.cache)
        width = int(w.tokens.shape[1])
        cand = window_positions(n0, width, targets)
        st.dec_calls.append({"n0": n0, "width": width, "hit": len(cand)})
        toks = w.tokens[0].tolist() if cand else []
        keep = [(j, a) for j, a in cand if window_valid(n0, toks, gen_ids, n_prompt, j)]
        if not keep:
            if cand:
                st.dec_calls[-1]["invalid"] = True
            return orig_pv(lm_, windows, capture_ids, verifier=verifier)
        st.mode, st.idx, st.abs, st.cur = (
            "dec",
            [j for j, _ in keep],
            [a for _, a in keep],
            {},
        )
        try:
            out = orig_pv(lm_, windows, capture_ids, verifier=verifier)
            mx.eval([r.hidden for r in out])
            st.commit()
        finally:
            st.mode, st.idx = None, []
        return out

    dflash_mod.forward = pv_forward  # type: ignore[assignment]

    from yunshu_engine.round_driver.driver import RoundDriver

    seen: dict[str, int] = {}
    orig_driver_forward = RoundDriver._forward

    def driver_forward(self, rows, lens, tokens):
        key = f"{type(self.batch).__module__}.{type(self.batch).__name__}.forward@{getattr(type(self.batch).forward, '__module__', '?')}:{state['armed']}"
        seen[key] = seen.get(key, 0) + 1
        return orig_driver_forward(self, rows, lens, tokens)

    RoundDriver._forward = driver_forward  # type: ignore[method-assign]
    orig_decode_step = RoundDriver._decode_step

    def decode_step(self):
        key = f"decode_step:{state['armed']}:batch={type(self.batch).__name__}:dflash={type(self.dflash).__name__}:layer={type(self.layer).__name__}:plain={self._pipeline_ok()}"
        seen[key] = seen.get(key, 0) + 1
        return orig_decode_step(self)

    RoundDriver._decode_step = decode_step  # type: ignore[method-assign]
    state["driver_forward_seen"] = seen

    orig_pre = ComposedLayer.prefill

    def pre(self, row, seg, start, end, **kw):
        if state["armed"] != "pre":
            return orig_pre(self, row, seg, start, end, **kw)
        st.spans.append((int(start), int(end)))
        hit = [a for a in sorted(targets) if start <= a < end]
        if not hit:
            return orig_pre(self, row, seg, start, end, **kw)
        st.mode, st.idx, st.abs, st.cur = "pre", [a - start for a in hit], hit, {}
        try:
            out = orig_pre(self, row, seg, start, end, **kw)
            mx.eval(out)
            st.commit()
        finally:
            st.mode, st.idx = None, []
        return out

    ComposedLayer.prefill = pre  # type: ignore[method-assign]
    return state


async def run(args) -> int:
    import mlx.core as mx
    import numpy as np

    from yunshu_engine import settings
    from yunshu_engine.arch.qwen35 import forward as q35_forward
    from yunshu_engine.engine import Engine as VLMEngine
    from yunshu_engine.text_utils import encode_raw_prompt
    from yunshu_engine.types import EngineConfig
    from yunshu_verify.refequiv.worker import pin_depth_model

    settings.set_override("YUNSHU_DRAFT", args.draft)
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    settings.set_override(
        "YUNSHU_APC_DISK", False
    )  # the same text in every process: no persistent tier
    engine = VLMEngine(args.model, EngineConfig(prefill_step_size=2048))
    await engine.start()
    tok = getattr(engine, "_tokenizer", None) or engine._processor.tokenizer
    model = engine._model
    lm = model.language_model if hasattr(model, "language_model") else model
    n_layers = len(lm.model.layers)
    is_linear = [bool(layer.is_linear) for layer in lm.model.layers]
    n_prompt = len(encode_raw_prompt(tok, PROMPT))
    res: dict[str, Any] = {
        "draft": args.draft,
        "n_prompt": n_prompt,
        "gen_len": args.gen_len,
        "pos": args.pos,
        "gdn_layers": [i for i, v in enumerate(is_linear) if v][:8],
        "attention_layers": [i for i, v in enumerate(is_linear) if not v],
    }

    async def gen(n: int, text: str = PROMPT, **kw):
        ids, lps, plp, cached = [], [], None, None
        async for out in engine.generate_stream(
            prompt=text,
            raw_prompt=True,
            max_tokens=n,
            min_tokens=n,
            temperature=0,
            logprobs=True,
            top_logprobs=0,
            **kw,
        ):
            if getattr(out, "error", None):
                raise RuntimeError(f"engine error: {out.error}")
            if plp is None and out.prompt_logprobs is not None:
                plp = out.prompt_logprobs
            if out.cached_tokens:
                cached = out.cached_tokens
            if out.new_token_ids:
                if not out.logprobs:
                    raise RuntimeError("a generated token without a logprob entry")
                ids.append(out.new_token_ids[0])
                lps.append(float(out.logprobs[0]["logprob"]))
        return ids, lps, plp, cached

    def out_json() -> None:
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")

    async def prefill_lps(ids: list[int]):
        text = tok.decode(ids)
        if (
            encode_raw_prompt(tok, PROMPT + text)
            != encode_raw_prompt(tok, PROMPT) + ids
        ):
            text = "".join(tok.decode([t]) for t in ids)
            if (
                encode_raw_prompt(tok, PROMPT + text)
                != encode_raw_prompt(tok, PROMPT) + ids
            ):
                raise RuntimeError(
                    "generated text does not re-tokenize to the generated ids"
                )
        _, _, plp, cached = await gen(1, PROMPT + text, prompt_logprobs=0)
        if not plp:
            raise RuntimeError("no prompt_logprobs returned")
        tail = [(e or {}).get("logprob") for e in plp[n_prompt:]]
        if len(tail) < len(ids):
            raise RuntimeError(f"prefill tail {len(tail)} < generated {len(ids)}")
        res["prefill_cached_tokens"] = cached
        return tail[: len(ids)]

    await gen(24)  # warm

    # 1. decode A (declp conditions)
    ids_a, lp_a, _, _ = await gen(args.gen_len)
    res["a_len"] = len(ids_a)
    g = args.pos
    if g >= len(ids_a):
        raise RuntimeError(f"position {g} >= generated {len(ids_a)}")
    res["a_token"] = tok.decode([ids_a[g]])
    res["a_lp_window"] = {
        str(k): lp_a[k] for k in range(max(1, g - 3), min(len(lp_a), g + 4))
    }

    # 2. decode B, depth pinned
    pin_depth_model()
    ids_b, lp_b, _, _ = await gen(args.cap_len)
    n = min(len(ids_a), len(ids_b))
    res["b_len"] = len(ids_b)
    res["b_ids_equal_a"] = ids_a[:n] == ids_b[:n]
    first_ne = next((i for i in range(n) if ids_a[i] != ids_b[i]), None)
    res["b_first_id_mismatch"] = first_ne
    res["b_lp_window"] = {
        str(k): lp_b[k] for k in range(max(1, g - 3), min(len(lp_b), g + 4))
    }
    res["b_vs_a_max_lp_delta"] = max(abs(lp_a[i] - lp_b[i]) for i in range(n))
    out_json()

    # 3. prefill over A's text
    pf = await prefill_lps(ids_a)
    deltas = [abs(lp_a[i] - pf[i]) for i in range(len(ids_a))]
    worst = sorted(range(len(deltas)), key=lambda i: -deltas[i])[:6]
    res["prefill_lp_window"] = {
        str(k): pf[k] for k in range(max(1, g - 3), min(len(pf), g + 4))
    }
    res["delta_at_pos"] = deltas[g]
    res["worst"] = [
        {
            "pos": i,
            "token": tok.decode([ids_a[i]]),
            "decode": lp_a[i],
            "prefill": pf[i],
            "delta": deltas[i],
        }
        for i in worst
    ]
    res["delta_window"] = {
        str(k): deltas[k] for k in range(max(1, g - 3), min(len(deltas), g + 4))
    }
    res["chunk"] = chunk_info(n_prompt + g - 1, n_prompt)
    out_json()
    print(
        json.dumps(
            {k: res[k] for k in ("delta_at_pos", "worst", "chunk", "b_ids_equal_a")}
        ),
        flush=True,
    )
    if args.no_capture:
        return 0

    # 4. capture
    a0 = n_prompt + g - 1
    targets = {a0 + d for d in range(-args.spread, args.spread + 1)}
    st = Store(mx, n_layers)
    state = install(lm, st, targets, ids_a, n_prompt)
    state["armed"] = "pre"
    pf2 = await prefill_lps(ids_a)
    state["armed"] = None
    res["prefill_rerun_identical"] = pf2 == pf
    res["prefill_spans_near"] = [
        s for s in st.spans if s[1] >= a0 - 256 and s[0] <= a0 + 256
    ]
    res["n_spans"] = len(st.spans)
    state["armed"] = "dec"
    ids_c, lp_c, _, _ = await gen(args.cap_len)
    state["armed"] = None
    res["capture_decode_ids_equal"] = ids_c == ids_b
    res["capture_decode_lps_equal"] = lp_c == lp_b
    res["patched_batches"] = state.get("patched_batches")
    res["driver_forward_seen"] = state.get("driver_forward_seen")
    res["dec_calls_summary"] = summarize_calls(st.dec_calls)
    res["dec_hit_calls"] = [c for c in st.dec_calls if c["hit"]]
    res["captured_dec"] = sorted(st.dec)
    res["captured_pre"] = sorted(st.pre)
    out_json()
    common = sorted(set(st.dec) & set(st.pre))
    if a0 not in common:
        raise RuntimeError(
            f"target {a0} not captured on both sides (dec {sorted(st.dec)}, pre {sorted(st.pre)})"
        )
    stages = stage_order(n_layers)
    gaps = {a: stage_gaps(st.dec[a], st.pre[a], stages) for a in common}
    neigh = [gaps[a] for a in common if a != a0]
    fe = first_excess(gaps[a0], neigh, stages)
    res["first_excess"] = (
        dict(fe, kind=stage_kind(fe["stage"], is_linear)) if fe else None
    )
    # lm_head logprob of the target hidden on each side (the head is the engine's own function)
    heads = {}
    for a in common:
        gi = a - n_prompt + 1  # generated index predicted at a
        row = {}
        for side, src in (("dec", st.dec), ("pre", st.pre)):
            h = mx.array(src[a]["final_out"][None]).astype(mx.bfloat16)
            lg = np.array(q35_forward.logits(lm, h).astype(mx.float32))[0]
            row[side] = logprob_of(lg, ids_a[gi])
        row["engine_dec"] = lp_a[gi]
        row["engine_pre"] = pf[gi]
        heads[str(gi)] = row
    res["head_logprob"] = heads
    # compact per-stage table: the target and the neighbours' worst, per stage
    tab = []
    for s in stages:
        if s not in gaps[a0]:
            continue
        nz = [n[s]["rel_l2"] for n in neigh if s in n]
        nm = [n[s]["max_abs"] for n in neigh if s in n]
        tab.append(
            {
                "stage": s,
                "t_rel": gaps[a0][s]["rel_l2"],
                "t_max": gaps[a0][s]["max_abs"],
                "n_rel_max": max(nz, default=None),
                "n_rel_med": sorted(nz)[len(nz) // 2] if nz else None,
                "n_max_max": max(nm, default=None),
            }
        )
    res["stage_table"] = tab
    res["per_position_final_out"] = {
        str(a - n_prompt + 1): gaps[a].get("final_out") for a in common
    }
    out_json()
    for r in tab:
        print(
            f"{r['stage']:>9} t_rel={r['t_rel']:.3e} t_max={r['t_max']:.3e} "
            f"n_rel_max={r['n_rel_max'] if r['n_rel_max'] is None else format(r['n_rel_max'], '.3e')} "
            f"n_rel_med={r['n_rel_med'] if r['n_rel_med'] is None else format(r['n_rel_med'], '.3e')}",
            flush=True,
        )
    print(
        json.dumps({"first_excess": res["first_excess"], "head_logprob": heads}),
        flush=True,
    )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", choices=("mtp", "off"), default="mtp")
    ap.add_argument("--gen-len", type=int, default=4096)
    ap.add_argument("--cap-len", type=int, default=800)
    ap.add_argument(
        "--pos", type=int, default=782, help="generated token index of the outlier"
    )
    ap.add_argument("--spread", type=int, default=3)
    ap.add_argument("--no-capture", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cap_len <= a.pos + a.spread + 2:
        ap.error("--cap-len must exceed --pos by a few tokens")
    return asyncio.run(run(a))


if __name__ == "__main__":
    sys.exit(main())
