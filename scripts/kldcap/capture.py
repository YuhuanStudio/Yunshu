"""Teacher-forced capture for the yv ``kld`` stage: one cold prefill per corpus window, top-K logprobs at every
position, from the engine of whatever source tree PYTHONPATH names.

  capture.py run --arm base|cand|ref --model DIR --cache-dir D --shard k/n [--env K=V ...] --out F.jsonl
  capture.py serve ARM <yunshu serve args>        (internal: the server process with the capture hooks)

Hooks (installed before the CLI starts, so any tree is measured with its own code): the final hidden state of
every prefill forward goes through the model's own ``lm_head`` in blocks, and the top-K ids / logprobs, the
logprob of the token that follows, and the input ids are kept per request. When the request's prompt phase
ends (``PromptProcessingBatch.generate``) the window is written to ``D/<window id>.npz``. The ``ref`` arm
replaces the QSA attention with dense fp32 attention over the same selected keys (slow, exact), for
Flash-Next (qwen4_exp); other architectures have no reference mode and fail closed.
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import json
import os
import sys
import time
from pathlib import Path

K = 32
BLOCK = 128
HEAD_ROWS = 8  # rows per Flash-Next head call (flashnext_head)
GROUP = 2048  # vocabulary slice of the two-stage top-K (top_k)
HEADS, KV, D, TOPK, QBLOCK = (
    (16, 24),
    2,
    256,
    512,
    4,
)  # query heads of the official Qwen4 release (16) and the Flash-Next preview (24)


def top_k(logits, k: int = K, group: int = GROUP):
    """The ``k`` largest logits of each row ``[b, V]`` and their ids, descending (ties: lower id first).

    Same result as ``argpartition`` over the full vocabulary followed by ``argsort(-vals)``, which on the
    GPU is a stable full-vocabulary merge sort (10.6 ms per 128-row block at V=248K; this: 3.7 ms). Each
    ``group``-wide vocabulary slice keeps its own top ``k`` (a single-threadgroup sort), and the
    union, which holds the row's top ``k`` under the same (value, id) order, is sorted again: ids
    ascending first, so the stable value sort breaks ties by id exactly as the full sort does."""
    import mlx.core as mx

    rows, vocab = logits.shape
    pad = (-vocab) % group
    x = logits
    if pad:  # -inf padding never reaches the top k of a row with k finite logits
        x = mx.concatenate(
            [logits, mx.full((rows, pad), -mx.inf, dtype=logits.dtype)], axis=1
        )
    groups = x.shape[1] // group
    local = mx.argpartition(x.reshape(rows, groups, group), kth=group - k, axis=-1)
    ids = (
        local[..., group - k :]
        + (mx.arange(groups, dtype=local.dtype) * group)[:, None]
    )
    ids = mx.sort(ids.reshape(rows, groups * k), axis=-1)
    vals = mx.take_along_axis(x, ids, axis=-1)
    # ascending (value, id): the last k are the top k
    keep = mx.argsort(vals, axis=-1)[:, -k:]
    ids = mx.take_along_axis(ids, keep, axis=-1)
    vals = mx.take_along_axis(vals, keep, axis=-1)
    order = mx.argsort(-vals, axis=-1)
    return mx.take_along_axis(ids, order, axis=-1), mx.take_along_axis(
        vals, order, axis=-1
    )


def reference_attend(
    queries, keys, values, block_indices, query_ends, scale, rows_per_chunk=64
):
    """Dense fp32 attention over each row's selected blocks and tail block: ``[1, H, T, 256]`` (H = 16 or 24)."""
    import mlx.core as mx

    gqa = int(queries.shape[1]) // KV

    rows = int(queries.shape[2])
    bi = mx.sort(block_indices.astype(mx.int32), axis=-1).reshape(rows, TOPK)
    qe = query_ends.astype(mx.int32).reshape(rows)
    kf, vf, qf = (
        keys[0].astype(mx.float32),
        values[0].astype(mx.float32),
        queries[0].astype(mx.float32),
    )
    offs = mx.arange(QBLOCK, dtype=mx.int32)
    tail_offs = mx.arange(QBLOCK - 1, dtype=mx.int32)
    outs = []
    for r0 in range(0, rows, rows_per_chunk):
        r1 = min(rows, r0 + rows_per_chunk)
        b, e = bi[r0:r1], qe[r0:r1]
        ids_sel = (b[:, :, None] * QBLOCK + offs).reshape(r1 - r0, -1)
        valid_sel = mx.repeat(b >= 0, QBLOCK, axis=1)
        ids_tail = mx.minimum(
            ((e // QBLOCK) * QBLOCK)[:, None] + tail_offs, kf.shape[1] - 1
        )  # invalid tail slots stay inside the keys
        tail_valid = ((e // QBLOCK) * QBLOCK)[:, None] + tail_offs < e[:, None]
        ids = mx.concatenate([mx.maximum(ids_sel, 0), ids_tail], axis=1)
        valid = mx.concatenate([valid_sel, tail_valid], axis=1)
        heads = []
        for g in range(KV):
            k_c, v_c = kf[g][ids], vf[g][ids]
            q_c = qf[gqa * g : gqa * g + gqa, r0:r1].transpose(1, 0, 2)
            s = mx.where(
                valid[:, None, :],
                mx.matmul(q_c, k_c.transpose(0, 2, 1)) * scale,
                -mx.inf,
            )
            heads.append(mx.matmul(mx.softmax(s, axis=-1), v_c))
        o = mx.concatenate(heads, axis=1)
        mx.eval(o)
        outs.append(o)
    return mx.concatenate(outs, axis=0).transpose(1, 0, 2)[None].astype(queries.dtype)


def _eligible(queries, keys, values, block_indices, kw) -> bool:
    import mlx.core as mx

    return bool(
        kw.get("causal")
        and not kw.get("allow_sparse_decode")
        and isinstance(keys, mx.array)
        and queries.ndim == 4
        and queries.shape[0] == 1
        and queries.shape[1] in HEADS
        and queries.shape[2] > 1
        and queries.shape[3] == D
        and keys.shape[:2] == (1, KV)
        and keys.shape[3] == D
        and block_indices.shape[-1] == TOPK
        and kw.get("block_size") == QBLOCK
    )


def tokenizer_dir(model_dir: str) -> str:
    """The directory the engine itself reads the tokenizer from (the official Qwen4 release ships a remote-code tokenizer, so its
    family hands out a plain fast tokenizer built from the checkpoint's files)."""
    from yunshu_engine.arch import registry

    config = json.loads((Path(model_dir) / "config.json").read_text())
    hooks = registry.load_hooks(config)
    hooks.before_load(config)
    return str(hooks.tokenizer_dir(model_dir))


def detect_arch(model_dir: str, decode: bool = False) -> str:
    """The architecture family the capture hooks know. Every other mlx-lm / mlx-vlm model is ``generic``: decode capture
    (teacher-forced T=1 steps) taps the round driver's draw and the text fast path's sampler, and prefill capture taps the
    generic layer's own model call (``install_generic_prefill``), so a dense text model (qwen2, llama, ...) gets its
    reference check too. A config with no model_type at all fails closed."""
    config = json.loads((Path(model_dir) / "config.json").read_text())
    kind = config.get("model_type") or config.get("text_config", {}).get("model_type")
    from yunshu_engine.arch.qwen4.family import is_qwen4_type

    if is_qwen4_type(kind):
        return "qwen4"
    if kind in ("qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"):
        return "qwen3_5"
    if (
        kind or decode
    ):  # decode capture is architecture-free; prefill capture needs a model_type to name the family
        return "generic"
    raise RuntimeError(f"kld capture has no hooks for model_type {kind!r}")


def upcast_attention(ref_calls: list[int]) -> None:
    """Reference mode for every architecture: standard attention accumulates in fp32."""
    import mlx.core as mx

    original = mx.fast.scaled_dot_product_attention

    def sdpa(queries, keys, values, *args, **kwargs):
        mask = kwargs.get("mask")
        if isinstance(mask, mx.array) and mask.dtype != mx.bool_:
            kwargs["mask"] = mask.astype(mx.float32)
        out = original(
            queries.astype(mx.float32),
            keys.astype(mx.float32),
            values.astype(mx.float32),
            *args,
            **kwargs,
        )
        ref_calls[0] += 1
        return out.astype(queries.dtype)

    mx.fast.scaled_dot_product_attention = sdpa


GDN_CALLS = [0]
HYBRID_ARCHS = ("qwen3_5", "qwen4")


def load_exactgdn():
    """The serve process runs this file as a script (no package): fall back to a plain import from its own directory."""
    try:
        from . import exactgdn
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import exactgdn
    return exactgdn


def exact_gdn(arch: str) -> None:
    """Reference arm: the GatedDeltaNet recurrence is the independent fp32 per-token one (exactgdn), not the served tree's kernel.
    Fails closed when the family has GDN layers and no module could be patched."""
    import importlib

    import mlx.core as mx

    exactgdn = load_exactgdn()

    if arch not in HYBRID_ARCHS:
        return
    try:
        importlib.import_module("mlx_vlm.models.qwen3_5.gated_delta")
    except ImportError:
        pass
    n = exactgdn.install(
        mx, exactgdn.find_modules(), mx.fast, lambda s: mx.eval(s), GDN_CALLS
    )
    if not n:
        raise RuntimeError(f"kld reference: no gated_delta module to patch for {arch}")


def make_recorder(
    arm: str, arch: str, outdir: Path, expect_file: Path, ref_calls: list
):
    """``(state, record, write_window, reset)`` of one capture arm: ``record(inputs, hidden, head)`` accumulates the top-k log-probs of a
    prompt segment (``head`` maps the hidden states to logits), ``write_window`` saves the finished window as ``<wid>.npz``."""
    import mlx.core as mx

    state: dict = {
        "lm": None,
        "tokens": [],
        "ids": [],
        "lp": [],
        "next": [],
        "carry": None,
        "active": False,
        "bad": False,
    }

    def record(inputs, hidden, head=None):
        if head is None:
            lm = state["lm"]
            head = getattr(lm, "lm_head", None) or lm.model.embed_tokens.as_linear
        tokens = inputs[0]
        rows = int(tokens.shape[0])
        tok_np = [int(x) for x in tokens.tolist()]
        for start in range(0, rows, BLOCK):
            stop = min(rows, start + BLOCK)
            logits = head(hidden[:, start:stop])[0].astype(mx.float32)  # [b, V]
            lse = mx.logsumexp(logits, axis=-1, keepdims=True)
            idx, vals = top_k(logits)
            lp = vals - lse
            # logprob of the token that follows each position inside this block (the last one waits)
            nxt = mx.array(tok_np[start + 1 : stop] + [0], dtype=mx.int32)
            chosen = mx.take_along_axis(logits, nxt[:, None], axis=-1)[:, 0] - lse[:, 0]
            mx.eval(idx, lp, chosen, logits[-1:], lse[-1:])
            if (
                state["carry"] is not None
            ):  # the previous block's last position: its next token is our first
                first = int(tok_np[start])
                state["next"][-1] = float(
                    (state["carry"][0][first] - state["carry"][1]).item()
                )
                state["carry"] = None
            state["ids"].append(idx.astype(mx.int32))
            state["lp"].append(lp)
            state["next"].extend(float(x) for x in chosen.tolist()[:-1])
            state["next"].append(float("nan"))
            state["carry"] = (logits[-1], lse[-1, 0])
        state["tokens"].extend(tok_np)

    def write_window() -> None:
        import numpy as np

        wid = json.loads(expect_file.read_text())["wid"]
        ids = np.concatenate([np.array(a) for a in state["ids"]], axis=0)
        lp = np.concatenate([np.array(a) for a in state["lp"]], axis=0).astype(
            np.float32
        )
        tmp = outdir / f"{wid}.tmp.npz"
        np.savez(
            tmp,
            ids=ids.astype(np.int32),
            lp=lp,
            next_lp=np.array(state["next"], dtype=np.float32),
            tokens=np.array(state["tokens"], dtype=np.int32),
            ref_calls=np.int64(ref_calls[0]),
            **(
                {"gdn_exact_calls": np.int64(GDN_CALLS[0])}
                if arm == "ref" and arch in HYBRID_ARCHS
                else {}
            ),
        )
        ref_calls[0] = 0
        GDN_CALLS[0] = 0
        tmp.rename(outdir / f"{wid}.npz")
        expect_file.unlink()

    def reset() -> None:
        state.update(
            tokens=[], ids=[], lp=[], next=[], carry=None, active=False, bad=False
        )

    return state, record, write_window, reset


def install(arm: str, arch: str = "qwen4") -> None:
    import mlx.core as mx
    from mlx_vlm.generate.ar import PromptProcessingBatch

    if arch == "generic":
        outdir = Path(os.environ["KLD_CACHE_DIR"])
        ref_calls = [0]
        if arm == "ref":
            upcast_attention(ref_calls)
        if os.environ.get("KLD_DECODE"):
            install_decode(arm, outdir / "_current.json", outdir, ref_calls)
        else:
            install_generic_prefill(arm, outdir / "_current.json", outdir, ref_calls)
        return
    if arch == "qwen4":
        from yunshu_engine.arch.qwen4.family import qwen4_first_module

        l4 = qwen4_first_module("language")
        if l4 is None:
            raise RuntimeError("no mlx-vlm language module for the Qwen4 family")
    elif arch == "qwen3_5":
        from mlx_vlm.models.qwen3_5 import (
            language as l4,
        )  # same hook names: LanguageModel and the *Model body
    else:
        raise RuntimeError(f"no capture hooks for {arch}")
    body_class = l4.Qwen4ExpModel if arch == "qwen4" else l4.Qwen3_5Model

    outdir = Path(os.environ["KLD_CACHE_DIR"])
    expect_file = outdir / "_current.json"
    ref_calls = [
        0
    ]  # forwards the reference attention replaced (saved with each window)
    state, record, write_window, reset = make_recorder(
        arm, arch, outdir, expect_file, ref_calls
    )

    if arm == "ref":
        upcast_attention(ref_calls)
        exact_gdn(arch)
    if arm == "ref" and arch == "qwen4":
        original = l4.dispatch_qsa_attention

        def dispatch(queries, keys, values, block_indices, query_ends, **kw):
            if _eligible(queries, keys, values, block_indices, kw):
                ref_calls[0] += 1
                return reference_attend(
                    queries, keys, values, block_indices, query_ends, float(kw["scale"])
                )
            return original(queries, keys, values, block_indices, query_ends, **kw)

        l4.dispatch_qsa_attention = dispatch
    elif arm == "cand":
        pass  # the candidate's own flags arrive through the environment

    if os.environ.get("KLD_DECODE"):
        install_decode(arm, expect_file, outdir, ref_calls)
        return  # decode capture replaces the prefill hooks: the prompt phase is not recorded

    lm_call = l4.LanguageModel.__call__

    def language_model_call(self, *args, **kwargs):
        state["lm"] = self
        return lm_call(self, *args, **kwargs)

    l4.LanguageModel.__call__ = language_model_call
    model_call = body_class.__call__

    def qwen4_model_call(self, inputs, *args, **kwargs):
        out = model_call(self, inputs, *args, **kwargs)
        if (
            state["lm"] is not None
            and not state.get(
                "in_driver"
            )  # the driver hook records this forward itself
            and inputs.shape[0] == 1
            and expect_file.exists()
        ):
            state["active"] = True
            record(inputs, out)
        return out

    body_class.__call__ = qwen4_model_call

    generate = PromptProcessingBatch.generate

    def finish(self, *args, **kwargs):
        result = generate(self, *args, **kwargs)
        if state["active"]:
            write_window()
            reset()
        return result

    PromptProcessingBatch.generate = finish
    install_driver(state, record, write_window, reset, expect_file)


def install_generic_prefill(
    arm: str, expect_file: Path, outdir: Path, ref_calls: list
) -> None:
    """Prefill capture for every model the round driver's generic layer serves (dense qwen2 / llama / gemma text, ...): each span the
    layer pushes through the model (``generic._call``: the prompt chunk, then the last prompt token) hands its full logits ``[1, T, V]``
    to the shared recorder, in prompt order; the window is written when ``_prefill_step`` emits the row's first token. A span that does
    not continue the recorded prompt (an APC-restored prefix, an interleaved row) marks the window bad: nothing is written, so the run
    fails closed (the same rule as the Qwen hooks)."""
    from yunshu_engine.round_driver import driver as rd
    from yunshu_engine.round_driver import generic as gen

    state, record, write_window, reset = make_recorder(
        arm, "generic", outdir, expect_file, ref_calls
    )
    original = gen._call

    started = [
        0
    ]  # prompt tokens whose span has begun (spans of one layer-major prefill run interleaved)

    def hooked_call(lm, row, *args, **kwargs):
        live = expect_file.exists()
        offset = _cache_offset(row.cache) if live else None
        before = started[0]
        if live and args:
            started[0] += int(args[0].shape[1])
        out = original(lm, row, *args, **kwargs)
        if expect_file.exists() and args:
            # Layer-major prefill (expert streaming) starts every span before the first one returns, so a span's cache offset at its
            # start is not its prompt position: the position is the tokens begun before it, and spans must still finish in order.
            from yunshu_engine import expert_stream

            if expert_stream._RUN is not None:
                bad = (
                    before != len(state["tokens"]) or (before == 0 and offset)
                )  # a restored prefix; None: the cache exposes no offset (GLM CacheList)
            else:
                bad = span_out_of_order(offset, before, len(state["tokens"]))
            if bad:
                state["bad"] = True
                print(
                    f"kld capture: span of {int(args[0].shape[1])} tokens at cache offset {offset!r}, {len(state['tokens'])} recorded, {before} begun: window marked bad",
                    file=sys.stderr,
                    flush=True,
                )
            elif not state["bad"]:
                state["active"] = True
                record(args[0], gen._logits_of(out), head=lambda h: h)
        elif expect_file.exists():
            print(
                f"kld capture: a model call with {len(args)} positional arguments is not a prompt span (kwargs {sorted(kwargs)})",
                file=sys.stderr,
                flush=True,
            )
        return out

    gen._call = hooked_call
    prefill_step = rd.RoundDriver._prefill_step

    def hooked_prefill_step(self, *a, **kw):
        events = prefill_step(self, *a, **kw)
        if state["active"] or state["bad"]:
            if events:  # the first token left: the prompt phase is over
                if state["active"] and not state["bad"]:
                    write_window()
                reset()
                started[0] = 0
        return events

    rd.RoundDriver._prefill_step = hooked_prefill_step


def topk_record(logits, forced_next: int | None = None):
    """Top-K ids / logprobs of one logits row ``[1, V]`` and the logprob of ``forced_next`` (NaN: none)."""
    import mlx.core as mx

    lg = logits.reshape(1, -1).astype(mx.float32)
    lse = mx.logsumexp(lg, axis=-1, keepdims=True)
    idx, vals = top_k(lg)
    lp = vals - lse
    chosen = (
        lg[0, forced_next] - lse[0, 0]
        if forced_next is not None
        else lse[0, 0] * mx.nan
    )
    mx.eval(idx, lp, chosen)
    return idx[0].astype(mx.int32), lp[0], float(chosen.item())


def reference_decode_attend(
    queries, keys, values, lengths, scale, slots, ref_calls=None
):
    """Dense fp32 attention for the decode window: token t of a row sees its first ``length - T + t + 1`` keys."""
    import mlx.core as mx

    T = int(queries.shape[2])
    span = int(lengths.max().item())
    ks = mx.take(keys, slots, axis=0)[..., :span, :].astype(mx.float32)
    vs = mx.take(values, slots, axis=0)[..., :span, :].astype(mx.float32)
    visible = lengths[:, None] - T + mx.arange(T)[None, :] + 1  # [B, T]
    mask = mx.arange(span)[None, None, :] < visible[:, :, None]
    out = mx.fast.scaled_dot_product_attention(
        queries.astype(mx.float32), ks, vs, scale=scale, mask=mask[:, None, :, :]
    )
    if ref_calls is not None:
        ref_calls[0] += 1
    return out.astype(queries.dtype)


class DecodeTap:
    """Teacher-forced decode capture: the window's forced tokens replace every draw, and the logits of each
    single-token decode step are recorded. A step that is not one row at one position (a speculative
    window, a second request) marks the window bad: nothing is written and the run fails closed."""

    def __init__(self, expect_file: Path, outdir: Path, ref_calls: list[int]):
        self.expect_file, self.outdir, self.ref_calls = expect_file, outdir, ref_calls
        self.reset()

    def reset(self) -> None:
        self.wid: str | None = None
        self.forced: list[int] = []
        self.drawn = 0
        self.ids: list = []
        self.lp: list = []
        self.next_lp: list[float] = []
        self.tokens: list[int] = []
        self.bad = ""

    def _arm(self) -> bool:
        if not self.expect_file.exists():
            return False
        if self.wid is None:
            doc = json.loads(self.expect_file.read_text())
            self.wid, self.forced = doc["wid"], [int(t) for t in doc["forced"]]
        return True

    def on_draw(self, kinds: list[str], logits, tokens):
        """One ``_draw`` call: returns the token array to use in place of the sampled one."""
        import mlx.core as mx

        if not self._arm() or self.bad:
            return tokens
        if kinds != ["p"] and kinds != ["d"]:
            self.bad = f"draw of {kinds} is not one row at one position"
            return tokens
        if logits is None or logits.size != logits.shape[-1] or int(tokens.size) != 1:
            self.bad = "decode window wider than one token (speculative decode on?)"
            return tokens
        i = self.drawn
        if i >= len(self.forced):
            return tokens
        if kinds == ["d"]:
            if i == 0:
                self.bad = "decode step before the prompt's first draw"
                return tokens
            ids, lp, nxt = topk_record(logits, self.forced[i])
            self.ids.append(ids)
            self.lp.append(lp)
            self.next_lp.append(nxt)
            self.tokens.append(self.forced[i - 1])
        self.drawn += 1
        out = mx.array([self.forced[i]], dtype=mx.int32)
        if len(self.tokens) == len(self.forced) - 1:
            self.write()  # resets the tap
        return out

    def write(self) -> None:
        import numpy as np

        tmp = self.outdir / f"{self.wid}.tmp.npz"
        np.savez(
            tmp,
            ids=np.stack([np.array(a) for a in self.ids]).astype(np.int32),
            lp=np.stack([np.array(a) for a in self.lp]).astype(np.float32),
            next_lp=np.array(self.next_lp, dtype=np.float32),
            tokens=np.array(self.tokens, dtype=np.int32),
            ref_calls=np.int64(self.ref_calls[0]),
        )
        self.ref_calls[0] = 0
        tmp.rename(self.outdir / f"{self.wid}.npz")
        self.expect_file.unlink()
        self.reset()


def install_decode(arm: str, expect_file: Path, outdir: Path, ref_calls) -> None:
    """Hook the round driver's ``_logits`` / ``_draw`` (the one place every decode path draws) and, for
    the reference arm, the ragged decode kernel (dense fp32 attention over the same cache)."""
    from yunshu_engine.kernels import ragged_attention as ra
    from yunshu_engine.round_driver import driver as rd

    tap = DecodeTap(expect_file, outdir, ref_calls)
    if arm == "ref":
        decode = ra.ragged_decode_attention

        def dense(queries, keys, values, lengths, scale, *a, **kw):
            if kw.get("k_scales") is not None or kw.get("slots") is None:
                return decode(queries, keys, values, lengths, scale, *a, **kw)
            return reference_decode_attend(
                queries, keys, values, lengths, scale, kw["slots"], ref_calls
            )

        ra.ragged_decode_attention = dense
    logits_fn, draw_fn = rd.RoundDriver._logits, rd.RoundDriver._draw
    seen: dict = {}

    def logits_hook(self, hidden):
        out = logits_fn(self, hidden)
        seen["logits"] = out
        return out

    def draw_hook(self, items, hidden, target_logits=None, **kwargs):
        seen["logits"] = target_logits
        draws = draw_fn(self, items, hidden, target_logits, **kwargs)
        if len(draws) == 1:
            it, tok, extra = draws[0]
            return [(it, tap.on_draw([it.kind], seen.get("logits"), tok), extra)]
        if draws:
            tap.on_draw(["many"] * len(draws), None, draws[0][1])
        return draws

    rd.RoundDriver._logits = logits_hook
    rd.RoundDriver._draw = draw_hook


def _cache_offset(cache) -> int | None:
    """Tokens already in a row's attention cache (None: no cache layer exposes an integer offset: a CacheList, an array-valued offset)."""
    for layer in cache:
        off = getattr(layer, "offset", None)
        if isinstance(off, int):
            return off
    return None


def span_out_of_order(offset: int | None, begun: int, recorded: int) -> bool:
    """True when a prompt span does not continue the recorded prompt (an APC-restored prefix, an interleaved row). The cache offset says so when a layer exposes
    one; a cache that exposes none (Inkling-2's, a GLM CacheList) must not mark every window bad, so the position is then the prompt tokens whose span began
    before this one, which a span-by-span prefill keeps equal to the tokens recorded."""
    return (begun != recorded) if offset is None else (offset != recorded)


def flashnext_head(fn, lm, hidden):
    """Flash-Next logits ``[1, R, V]`` of hidden ``[1, R, hc * D]``, HEAD_ROWS rows per head call.

    The 8-bit head runs the exact verify qmv kernel, which keeps ``R`` rows of accumulators per thread:
    at R = 128 they spill (1.58 s per block, 101 of the 107 s an 8K window took). Each row's arithmetic
    does not depend on R (the row-invariant verify head), so the logits are bit-identical; 8 rows take
    30 ms per 128 (gpuq 1112-220608-00-kldfast-headprobe)."""
    import mlx.core as mx

    h = hidden[0]
    rows = int(h.shape[0])
    return mx.concatenate(
        [fn.logits(lm, h[i : i + HEAD_ROWS]) for i in range(0, rows, HEAD_ROWS)]
    )[None]


def install_driver(state, record, write_window, reset, expect_file) -> None:
    """The round driver prefills through ``lane_forward`` (one segment per step) instead of the
    upstream prefill: each segment's hidden states go through the driver's own head, in prompt order,
    and the window is written when ``_prefill_step`` emits the row's first token (a one-token request).
    A segment that does not continue the recorded prompt (an APC-restored prefix, a second request)
    marks the window bad: nothing is written, so the run fails closed."""
    try:
        from yunshu_engine.arch.qwen35 import forward as fwd
        from yunshu_engine.round_driver import driver as rd
    except ImportError:
        return  # a tree without the round driver: the upstream hooks above are the whole path

    def hooked(forward_fn, head_of):
        """Wrap a segment forward ``(lm, seg, **kw) -> hidden`` so each prompt segment is recorded."""

        def run(lm, seg, **kwargs):
            offset = _cache_offset(seg.cache) if expect_file.exists() else None
            state["in_driver"] = (
                True  # Flash-Next's prefill calls the (hooked) model body inside
            )
            try:
                out = forward_fn(lm, seg, **kwargs)
            finally:
                state["in_driver"] = False
            if expect_file.exists():
                if offset != len(
                    state["tokens"]
                ):  # a restored prefix, or an interleaved row
                    state["bad"] = True
                elif not state["bad"]:
                    state["active"] = (
                        True  # state["lm"] stays unset: the body hook must not record too
                    )
                    record(seg.tokens[None], out[None], head=head_of(lm))
            return out

        return run

    fwd.lane_forward = hooked(
        fwd.lane_forward, lambda lm: lambda h: fwd.logits(lm, h[0])[None]
    )
    # Flash-Next (Qwen4 family) prefills through flashnext.prefill, not lane_forward: without this hook
    # no window is ever recorded ("the capture hook wrote no window").
    from yunshu_engine.arch.qwen4 import flashnext as fn

    fn.prefill = hooked(fn.prefill, lambda lm: lambda h: flashnext_head(fn, lm, h))
    prefill_step = rd.RoundDriver._prefill_step

    def hooked_prefill_step(self, *args, **kwargs):
        events = prefill_step(self, *args, **kwargs)
        if state["active"] or state["bad"]:
            if events:  # the first token left: the prompt phase is over
                if state["active"] and not state["bad"]:
                    write_window()
                reset()
        return events

    rd.RoundDriver._prefill_step = hooked_prefill_step


def decode_split(tokenizer, text: str, steps: int) -> tuple[str, list[int]]:
    """The window as (prefix text to prefill, the ``steps + 1`` reference tokens to force one at a time)."""
    ids = [int(t) for t in tokenizer(text)["input_ids"]]
    if len(ids) < steps + 2:
        raise RuntimeError(f"window of {len(ids)} tokens is shorter than {steps} steps")
    cut = len(ids) - steps - 1
    return tokenizer.decode(ids[:cut]), ids[cut:]


def ask(url: str, model: str, text: str, max_tokens: int = 1) -> tuple[int, float]:
    """One completion of ``max_tokens`` tokens; (prompt tokens, wall seconds)."""
    import urllib.error
    import urllib.request

    from . import qauth

    body = dict(model=model, prompt=text, max_tokens=max_tokens, temperature=0)
    req = urllib.request.Request(
        url + "/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", **qauth.HEADERS},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            reply = json.load(r)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"/v1/completions {exc.code}: {exc.read()[:300]!r}") from exc
    return int((reply.get("usage") or {})["prompt_tokens"]), time.perf_counter() - t0


def serve_argv(arm: str, arch: str, model: str, sets: dict) -> list[str]:
    """The hooked server in place of ``yunshu serve``: ``<python> capture.py serve ARM ARCH serve -m MODEL --host H --set K=V ... --port``
    (the verification Server appends the port). ``python`` is the arm's interpreter."""
    argv = [
        PYTHON,
        str(Path(__file__).resolve()),
        "serve",
        arm,
        arch,
        "serve",
        "-m",
        model,
        "--host",
        "127.0.0.1",
    ]
    for k, v in sorted(sets.items()):
        argv += ["--set", f"{k}={v}"]
    return [*argv, "--port"]


PYTHON = sys.executable  # replaced by `run` with the arm's interpreter


def capture_env(args, steps: int) -> dict:
    """The server env of a capture arm; --env extras win except the draft mode of a decode capture."""
    env = {
        "YUNSHU_DRAFT": "off",
        "YUNSHU_APC_DISK": "0",
        "YUNSHU_APC_MEMORY_GB": "0",
        "YUNSHU_NEXT_TURN_PREFILL": "off",
        "YUNSHU_CONSOLE": "0",
        "YUNSHU_AUTH_DISABLED": "1",
        # the reference must not use Yunshu's tile attention kernel: stock attention is what gets upcast
        # the engine's tensor-unit sparse prefill wraps dispatch_qsa_attention at model load, outside
        # the reference hook, and would answer every eligible call itself (ref == base, KLD 0)
        **(
            {"YUNSHU_PREFILL_ATTENTION": "stock", "YUNSHU_QSA_SPARSE_PREFILL": "0"}
            if args.arm == "ref"
            else {}
        ),
        **dict(kv.split("=", 1) for kv in args.env),
    }
    if steps:
        # the decode hook forces tokens one step at a time; a speculative round never reaches it
        env["YUNSHU_DRAFT"] = "off"
    return env


def run(args) -> None:
    """The windows of one shard for one arm. The job process is the harness's own tree; the server it starts is the arm's: its source
    tree (``--tree``) and, for an arm with its own virtual environment, its interpreter (``--python``)."""
    global PYTHON
    from yunshu_verify.target import Server

    from . import corpus, qauth

    PYTHON = getattr(args, "python", None) or sys.executable
    arch = detect_arch(args.model, decode=bool(getattr(args, "decode_steps", 0)))
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["KLD_CACHE_DIR"] = str(cache)
    k, n = (int(x) for x in args.shard.split("/"))
    windows = corpus.load_texts()[k::n]
    todo = [w for w in windows if not (cache / f"{w['id']}.npz").exists()]
    steps = int(getattr(args, "decode_steps", 0) or 0)
    tokenizer = None
    if steps and todo:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir(args.model))

    out = Path(args.out)
    rows = []
    if todo:
        env = capture_env(args, steps)
        sets, private = qauth.lock(
            {kk: v for kk, v in env.items() if kk.startswith("YUNSHU_")}
        )
        proc = {
            "KLD_CACHE_DIR": str(cache),
            **({"KLD_DECODE": "1"} if steps else {}),
            **{kk: v for kk, v in env.items() if not kk.startswith("YUNSHU_")},
        }
        tree = Path(getattr(args, "tree", None) or Path(__file__).resolve().parents[2])
        proc["PYTHONPATH"] = f"{tree / 'python'}:{tree}"
        log = cache / f"_server.{args.arm}.{k}of{n}.log"
        srv = Server(
            Path(args.model),
            private,
            log,
            argv=serve_argv(args.arm, arch, args.model, sets),
            proc_env=proc,
        )
        try:
            srv.wait_ready()
            ask(srv.url, srv.model_id, "Say hi.", 8)
            for w in todo:
                text, forced = w["text"], []
                if steps:
                    text, forced = decode_split(tokenizer, w["text"], steps)
                (cache / "_current.json").write_text(
                    json.dumps(dict(wid=w["id"], forced=forced))
                )
                tokens, wall = ask(
                    srv.url, srv.model_id, text, len(forced) if steps else 1
                )
                if not (cache / f"{w['id']}.npz").exists():
                    raise RuntimeError(
                        f"{w['id']}: the capture hook wrote no window (prompt_tokens={tokens})"
                    )
                rows.append(
                    dict(id=w["id"], prompt_tokens=tokens, wall_s=round(wall, 2))
                )
                print(json.dumps(rows[-1]), flush=True)
        finally:
            srv.stop()
            (cache / "_current.json").unlink(missing_ok=True)
    with out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
        fh.write(
            json.dumps(dict(complete=True, windows=len(windows), captured=len(rows)))
            + "\n"
        )


def main(argv=None) -> int:
    _hermetic.scrub(in_place=True)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["serve"]:
        argv.pop(0)
        arm = argv.pop(0)
        arch = argv.pop(0)
        if os.environ.get(
            "KLD_PREFILL_STEP"
        ):  # noise measurement: the same arithmetic with another chunking
            from yunshu_engine import memory_admission

            memory_admission.PREFILL_STEP = int(os.environ["KLD_PREFILL_STEP"])
        install(arm, arch)
        from yunshu_cli import main as cli

        sys.argv = [sys.argv[0], *argv]
        cli()
        return 0
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=["base", "cand", "ref"], required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--cache-dir", required=True)
    r.add_argument("--shard", default="0/1")
    r.add_argument("--env", action="append", default=[])
    r.add_argument(
        "--decode-steps",
        type=int,
        default=0,
        help="teacher-forced decode capture of this many T=1 steps after the window's prefix",
    )
    r.add_argument(
        "--tree",
        required=True,
        help="the source tree of the arm's server (its python/ is its PYTHONPATH)",
    )
    r.add_argument(
        "--python",
        help="the arm's own interpreter (a dependency-upgrade arm); default: this one",
    )
    r.add_argument("--out", required=True)
    a = p.parse_args(argv)
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
