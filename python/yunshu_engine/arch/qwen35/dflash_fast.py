# Upstream (derived): jundot/omlx (Apache-2.0) omlx/patches/qwen35_gdn_prework.py @ a98d8c8c (prework_source)
"""Transaction-local GDN helpers for the certified DFlash fast tree.

The gate calculations and replay retain tree_verify's exact arithmetic. Gate
arrays live in the current TreeResult, rather than a global id-keyed cache.
"""

import hashlib
import logging
from typing import Any

import mlx.core as mx

from yunshu_engine import gpu_window, settings
from yunshu_engine.arch.qwen35 import tree_verify as tv
from yunshu_engine.arch.qwen35.dflash_plan import live_bound

logger = logging.getLogger(__name__)


def pack_readback(target, window, parents, ranks):
    """target | window | parents | ranks as one int32 array: one transfer and one ``tolist``
    instead of four (token ids and row numbers all fit in int32)."""
    parts = [target, window, parents]
    if ranks is not None:
        parts.append(ranks)
    return mx.concatenate([p.reshape(-1).astype(mx.int32) for p in parts])


def unpack_readback(values, n_target, n_window, n_parents, has_ranks):
    a, b = n_target, n_target + n_window
    c = b + n_parents
    return values[:a], values[a:b], values[b:c], (values[c:] if has_ranks else None)


def observe_budget(budget, copied, n, landed, ms, *, first=False) -> bool:
    """Feed a round to the cost-aware node budget, unless it was a copy round.

    A copy round runs no drafter (about 10 ms of GPU work less) and its accepted path is a
    copied chain, not ranks of the draft tree. Recorded under its length ``n`` it made a
    short budget look ~10 ms cheaper than it is (a 5-row cycle read 41 ms against 50-56 ms
    for tree rounds of 3 and 6+ rows) and trained the per-rank landing estimates on chain
    positions."""
    if copied:
        return False
    budget.observe(n, landed, ms, first=first)
    return True


_KERNELS: dict[str, Any] = {}

# The fast tree used to stop at 10240 live keys and 256 generated tokens. Those
# limits came from sweeps made while every non-prefix commit copied the whole
# key/value buffer (tree_verify.compact_kv); with that fixed the tree wins at
# 32K-128K (27B oQ4e + DFlash2, M5, see PERF_TREND). The limits stay as safety
# bounds only: kernels were bit-checked to 131072 keys; 262144 is the model's.
# The old 512-token performance cutoff kept short requests on chain for their
# whole lifetime. Attention tile width does not constrain live-context length.
CONTEXT_MIN = 1
CONTEXT_LIMIT = 262144
GENERATED_LIMIT = 1 << 30


def live_eligible(context, generated=0):
    return CONTEXT_MIN <= context + generated < CONTEXT_LIMIT


def context_length(lm, cache):
    """Committed positions in the live target KV, including restored APC state."""
    from yunshu_engine.blocks import kv as ragged_kv

    index = getattr(getattr(lm, "model", None), "fa_idx", None)
    if index is None or not 0 <= index < len(cache):
        return None
    return ragged_kv._lane_length(cache[index])


def round_room(current, remaining, emitted=0):
    """Finish at the certificate boundary without publishing a fast-tree overrun."""
    return min(
        remaining,
        max(0, CONTEXT_LIMIT - current),
        max(0, GENERATED_LIMIT - emitted),
    )


def _name(base, source):
    return (
        base + "_" + hashlib.sha256((tv.gv._HELPERS + source).encode()).hexdigest()[:16]
    )


_GATHER_OLD = """            const T xv = input_row < uint(NKEEP)
                ? conv_state[(batch_idx * uint(NKEEP) + input_row) * uint(C) + channel]
                : qkv[(batch_idx * uint(S) + input_row - uint(NKEEP)) * uint(C) + channel];
"""
_GATHER_NEW = """            T xv;
            if (input_row < uint(NKEEP)) {
                const uint sidx = uint(conv_idx[batch_idx * uint(NKEEP) + input_row]);
                xv = sidx < uint(NKEEP)
                    ? conv_prev[sidx * uint(C) + channel]
                    : qkv[(sidx - uint(NKEEP)) * uint(C) + channel];
            } else {
                xv = qkv[(batch_idx * uint(S) + input_row - uint(NKEEP)) * uint(C) + channel];
            }
"""
_STATE_TAIL = "    if (S < NKEEP && row == 0) {"


def prework_source():
    """The GDN prework with the conv window gathered inside the kernel.

    The fast tree built each row's three conv inputs with a concatenate and a
    gather (two dispatches and a copy per GDN layer). Reading the same bf16
    values straight from the cached conv tail and the window rows leaves every
    product and sum untouched. The conv-state output is unused here, so its
    writes are dropped. Derived from omlx's qwen35_gdn_prework (Apache-2.0)."""
    from yunshu_engine.arch.qwen35.kernels.omlx import qwen35_gdn_prework as gp
    from yunshu_engine.kernels import gdn_qk_eps

    # the q/k RMS epsilon marker is filled exactly as for the omlx kernel itself
    source = gdn_qk_eps.render(gp._SOURCE, "float(DK)")
    if source.count(_GATHER_OLD) != 1 or source.count(_STATE_TAIL) != 1:
        raise RuntimeError("prework source changed")
    source = source.replace(_GATHER_OLD, _GATHER_NEW)
    return source[: source.index(_STATE_TAIL)]


def prework_gather(mixed, conv_prev, conv_idx, layer):
    """q, k, v of every window row, the conv window read through ``conv_idx``."""
    if "prework" not in _KERNELS:
        source = prework_source()
        _KERNELS["prework"] = mx.fast.metal_kernel(
            name=_name("yunshu_tree_prework", source),
            input_names=[
                "qkv",
                "conv_prev",
                "conv_idx",
                "conv_w",
                "q_scale",
                "k_scale",
            ],
            output_names=["q_out", "k_out", "v_out"],
            source=source,
        )
    w, c_dim = int(mixed.shape[1]), int(mixed.shape[2])
    hk, hv = layer.num_k_heads, layer.num_v_heads
    dk, dv = layer.head_k_dim, layer.head_v_dim
    dtype = mixed.dtype
    inv = dk**-0.5
    return _KERNELS["prework"](
        inputs=[
            mixed.reshape(w, 1, c_dim),
            conv_prev,
            conv_idx,
            layer.conv1d.weight,
            mx.array(inv * inv, dtype=dtype),
            mx.array(inv, dtype=dtype),
        ],
        template=[
            ("T", dtype),
            ("HK", hk),
            ("HV", hv),
            ("DK", dk),
            ("DV", dv),
            ("NKEEP", 3),
            ("C", c_dim),
            ("S", 1),
            ("L2", 0),
        ],
        grid=(32, w, 2 * hk + hv),
        threadgroup=(32, 1, 1),
        output_shapes=[(w, 1, hk, dk), (w, 1, hk, dk), (w, 1, hv, dv)],
        output_dtypes=[dtype] * 3,
    )


def _gate_values(a, b, alog, dt):
    source = """
    uint gi=thread_position_in_grid.x;
    if(gi>=N)return;
    uint hv=gi%Hv;
    float neg_a=-metal::precise::exp(static_cast<float>(A_log[hv]));
    InT dtb=dt_bias[hv];
    G[gi]=gdn_decay(a[gi],dtb,neg_a);
    BETA[gi]=gdn_beta(b[gi]);
    """
    if "gates" not in _KERNELS:
        _KERNELS["gates"] = mx.fast.metal_kernel(
            name=_name("yunshu_tree_gates", source),
            input_names=["a", "b", "A_log", "dt_bias"],
            output_names=["G", "BETA"],
            source=source,
            header=tv.gv._HELPERS,
        )
    return _KERNELS["gates"](
        inputs=[a, b, alog, dt],
        template=[("InT", a.dtype), ("Hv", a.shape[-1]), ("N", a.size)],
        grid=(a.size, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[a.shape] * 2,
        output_dtypes=[mx.float32] * 2,
    )


# Gates of row t: lanes 0..31 hold rows 0..31 (one shuffle); a wider window's later rows
# load theirs. Every lane runs the shuffle (uniform control flow).
WIDE_G = "float gt = simd_shuffle(lane_g, ushort(t & 31)); if (t >= 32) gt = G[{0}];"
WIDE_B = "float bt = simd_shuffle(lane_b, ushort(t & 31)); if (t >= 32) bt = BETA[{0}];"
_ROW_GATE = "(b_idx * P + row) * Hv + hv"


def _forward_kernel():
    if "forward" not in _KERNELS:
        source = tv._TREE_GDN
        edits = {
            "gdn_decay(a[gi], dtb, neg_a)": "G[gi]",
            "gdn_beta(b[gi])": "BETA[gi]",
            "float states[T][NK];": "float states[LIVE][NK];",
            "states[par][i]": "states[read_slots[t]][i]",
            "states[t][i] = st[i];": "if (write_slots[t] >= 0) states[write_slots[t]][i] = st[i];",
            # rows past one simdgroup's lanes read their (precomputed) gates directly:
            # the same floats the shuffle would deliver, so windows up to FAST_MAX_ROWS
            "float gt = simd_shuffle(lane_g, ushort(t));": WIDE_G.format("t * Hv + hv"),
            "float bt = simd_shuffle(lane_b, ushort(t));": WIDE_B.format("t * Hv + hv"),
        }
        for old, new in edits.items():
            if source.count(old) != 1:
                raise RuntimeError("tree recurrence source changed: " + old)
            source = source.replace(old, new)
        _KERNELS["forward"] = mx.fast.metal_kernel(
            name=_name("yunshu_tree_last_use", source),
            input_names=[
                "state_in",
                "A_log",
                "dt_bias",
                "q",
                "k",
                "v",
                "a",
                "b",
                "parents",
                "G",
                "BETA",
                "read_slots",
                "write_slots",
            ],
            output_names=["y"],
            source=source,
            header=tv.gv._HELPERS,
        )
    return _KERNELS["forward"]


def _wide_replay(source):
    for old, new in (
        ("float gt = simd_shuffle(lane_g, ushort(t));", WIDE_G.format(_ROW_GATE)),
        ("float bt = simd_shuffle(lane_b, ushort(t));", WIDE_B.format(_ROW_GATE)),
    ):
        if source.count(old) != 1:
            raise RuntimeError("replay source changed: " + old)
        source = source.replace(old, new)
    return source


def _replay_kernel():
    if "replay" not in _KERNELS:
        source = _wide_replay(
            tv._REPLAY_PATH.replace("gdn_decay(pa[gi], dtb, neg_a)", "G[gi]").replace(
                "gdn_beta(pb[gi])", "BETA[gi]"
            )
        )
        _KERNELS["replay"] = mx.fast.metal_kernel(
            name=_name("yunshu_tree_gate_replay", source),
            input_names=[
                "state_in",
                "A_log",
                "dt_bias",
                "pk",
                "pv",
                "G",
                "BETA",
                "path",
                "count",
            ],
            output_names=["state_out"],
            source=source,
            header=tv.gv._HELPERS,
        )
    return _KERNELS["replay"]


def _replay_tail_kernel():
    if "replay_tail" not in _KERNELS:
        source = _wide_replay(
            (tv._REPLAY_PATH + tv._TAIL_COPY)
            .replace("gdn_decay(pa[gi], dtb, neg_a)", "G[gi]")
            .replace("gdn_beta(pb[gi])", "BETA[gi]")
        )
        _KERNELS["replay_tail"] = mx.fast.metal_kernel(
            name=_name("yunshu_tree_gate_replay_tail", source),
            input_names=[
                "state_in",
                "A_log",
                "dt_bias",
                "pk",
                "pv",
                "G",
                "BETA",
                "path",
                "count",
                *tv.TAIL_INPUTS,
            ],
            output_names=["state_out", "tail_out"],
            source=source,
            header=tv.gv._HELPERS,
        )
    return _KERNELS["replay_tail"]


class GateRows(tuple):
    def __new__(cls, k, v, a, b, g, beta):
        result = super().__new__(cls, (k, v, a, b))
        result.gates = (g, beta)
        return result

    def replay_tail(self, layer, state, path, count, conv_prev, mixed, conv_idx):
        k, v, _, _ = self
        g, beta = self.gates
        geo = tv.gv._geometry(layer, 1)
        out, tail = _replay_tail_kernel()(
            inputs=[
                state,
                layer.A_log,
                layer.dt_bias,
                k,
                v,
                g,
                beta,
                path,
                count,
                conv_prev,
                mixed,
                conv_idx,
            ],
            template=[
                ("InT", k.dtype),
                ("Hk", geo["Hk"]),
                ("Hv", geo["Hv"]),
                ("Dk", geo["Dk"]),
                ("Dv", geo["Dv"]),
                ("P", k.shape[1]),
                *tv.tail_template(conv_prev),
            ],
            grid=geo["grid"],
            threadgroup=(32, 4, 1),
            output_shapes=[state.shape, tuple(conv_prev.shape)],
            output_dtypes=[mx.float32, conv_prev.dtype],
        )
        return out, tail

    def replay(self, layer, state, path, count):
        k, v, _, _ = self
        g, beta = self.gates
        geo = tv.gv._geometry(layer, 1)
        return _replay_kernel()(
            inputs=[state, layer.A_log, layer.dt_bias, k, v, g, beta, path, count],
            template=[
                ("InT", k.dtype),
                ("Hk", geo["Hk"]),
                ("Hv", geo["Hv"]),
                ("Dk", geo["Dk"]),
                ("Dv", geo["Dv"]),
                ("P", k.shape[1]),
            ],
            grid=geo["grid"],
            threadgroup=(32, 4, 1),
            output_shapes=[state.shape],
            output_dtypes=[mx.float32],
        )[0]


def gdn_forward(shape, layer, state, q, k, v, a, b):
    g, beta = _gate_values(a, b, layer.A_log, layer.dt_bias)
    hk, hv = layer.num_k_heads, layer.num_v_heads
    dk, dv = layer.head_k_dim, layer.head_v_dim
    y = _forward_kernel()(
        inputs=[
            state,
            layer.A_log,
            layer.dt_bias,
            q,
            k,
            v,
            a,
            b,
            shape.parents_array(),
            g,
            beta,
            *shape.state_slots(),
        ],
        template=[
            ("InT", q.dtype),
            ("Hk", hk),
            ("Hv", hv),
            ("Dk", dk),
            ("Dv", dv),
            ("T", shape.width),
            ("LIVE", 1 if shape.is_chain else live_bound(shape.width)),
        ],
        grid=(32, dv, hv),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, shape.width, hv, dv)],
        output_dtypes=[q.dtype],
    )[0]
    return y, GateRows(k, v, a, b, g, beta)


class Verifier:
    """Use virtual column groups without mutating the shared verifier."""

    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def _linears(self, members, x):
        from yunshu_engine.kernels.lane_virtual import grouped_linears

        members = tuple(members)
        result = grouped_linears(members, x)
        return self.original._linears(members, x) if result is None else result

    def _swiglu_down(self, feed_forward, x):
        """The dense MLP with SwiGLU and the down projection's group sums in one launch
        (``kernels.swiglu_xsum``); None when the layer or call is not covered."""
        from yunshu_engine.blocks import linear as ll
        from yunshu_engine.kernels import swiglu_xsum
        from yunshu_engine.kernels.tensorfold import lane_qmm

        gate_proj = getattr(feed_forward, "gate_proj", None)
        up_proj = getattr(feed_forward, "up_proj", None)
        down = getattr(feed_forward, "down_proj", None)
        if (
            not isinstance(down, ll.LaneLinear)
            or not isinstance(gate_proj, ll.LaneLinear)
            or not isinstance(up_proj, ll.LaneLinear)
            or hasattr(feed_forward, "switch_mlp")
            or x.ndim != 3
            or x.dtype != mx.bfloat16
            or down.group_size != 64
            or not 0 < x.shape[0] * x.shape[1] <= lane_qmm.MAX_ROWS
            or (ll.STOCK_ROWS and x.shape[0] * x.shape[1] > ll.STOCK_ROWS)
            or down.input_dims != gate_proj.output_dims
            or "bias" in down
            or down.input_dims % 64
            or not swiglu_xsum.available()
        ):
            return None
        from yunshu_engine.kernels import gdn_prefill

        if gdn_prefill.split_enabled() and gdn_prefill.in_prefill():
            return None
        gate, up = self._linears((gate_proj, up_proj), x)
        rows = int(gate.shape[0] * gate.shape[1])
        n = int(gate.shape[-1])
        fused = swiglu_xsum.swiglu_xsum(gate.reshape(rows, n), up.reshape(rows, n))
        if fused is None:
            return None
        act2, xs = fused
        act = act2.reshape(gate.shape)
        swiglu_xsum.register(act, xs)
        y = down._rows(act2, cache_input=act)
        return y.reshape(*x.shape[:-1], down.output_dims)

    def _feed_forward(self, feed_forward, x):
        if getattr(feed_forward, "down_proj", None) is not None:
            out = self._swiglu_down(feed_forward, x)
            if out is not None:
                return out
        method = self.original._feed_forward
        if hasattr(method, "__func__"):
            return method.__func__(self, feed_forward, x)
        return method(feed_forward, x)


def draft_split_k(projection) -> int | None:
    """K slices for a drafter projection: drafts are verified, so its bits need not follow the
    target's shape-fixed split. Eight slices where each keeps at least eight 64-groups (the
    stacked 5120 -> 34816 gate|up at 16 rows, 8-bit: 0.725 -> 0.534 ms on M5 Max); None keeps
    the shape's own split."""
    bits, k = getattr(projection, "bits", 4), getattr(projection, "input_dims", 0)
    if bits == 4:
        return None
    return 8 if (k // 64) // 8 >= 8 else None


class PrivateProjections:
    """Keep original drafter projections for fallback requests; parents are weak."""

    def __init__(self, draft):
        import weakref

        import mlx.nn as nn

        from yunshu_engine.blocks import linear as lane_linear

        self.bindings = []
        pending = []
        for _, parent in list(draft.named_modules()):
            for key, child in parent.children().items():
                if isinstance(child, nn.QuantizedLinear) and lane_linear.eligible(
                    child
                ):
                    converted = lane_linear.LaneLinear.from_quantized(child)
                    converted.sk = draft_split_k(converted)
                    self.bindings.append((weakref.ref(parent), key, child, converted))
                    pending.extend([converted.weight, converted.sbt])
        if pending:
            mx.eval(pending)

    def bind(self, enabled):
        for parent, key, original, converted in self.bindings:
            module = parent()
            if module is not None:
                module.update_modules({key: converted if enabled else original})

    def view_of(self, draft):
        """An immutable private copy of the drafter whose eligible projections are the lane
        versions, so the fast tree reads it directly instead of swapping modules in and out of
        the shared drafter twice a round. The shared drafter (fallback requests) is untouched:
        the view copies only the module wrappers on the path to a converted projection and
        shares every weight array. Request-level state (target binding, draft vocabulary) is
        refreshed from the drafter by ``sync_view``."""
        view = getattr(self, "_view", None)
        if view is None:
            lanes = {
                id(original): converted for _, _, original, converted in self.bindings
            }
            view = self._view = _copy_with(draft, lanes)
            from yunshu_engine.arch.qwen35.dflash_tree import compile_layers

            compile_layers(view)
        sync_view(view, draft)
        return view


def _copy_with(module, lanes):
    """``module`` as a new wrapper tree with ``lanes[id(child)]`` swapped in for those children."""
    import mlx.nn as nn

    def convert(value):
        if id(value) in lanes:
            return lanes[id(value)]
        if isinstance(value, nn.Module):
            return _copy_with(value, lanes)
        if isinstance(value, list):
            return [convert(v) for v in value]
        if isinstance(value, tuple):
            return tuple(convert(v) for v in value)
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        return value

    new = type(module).__new__(type(module))
    new.__dict__.update(module.__dict__)
    for key, value in dict.items(module):
        dict.__setitem__(new, key, convert(value))
    return new


def sync_view(view, draft):
    """Per-request attributes the drafter gets from ``bind`` / the engine after the view exists."""
    for key in ("embed_tokens", "lm_head", "embed_scale", "argmax_from_hidden"):
        if key in draft.__dict__ or key in draft:
            setattr(view, key, getattr(draft, key))
    for key in ("_draft_vocab", "accept_lens", "draft_lens", "_greedy_token"):
        if key in draft.__dict__:
            view.__dict__[key] = draft.__dict__[key]


def prepare(draft):
    private = getattr(draft, "_yunshu_fast_projections", None)
    if private is None:
        private = PrivateProjections(draft)
        object.__setattr__(draft, "_yunshu_fast_projections", private)
    return private


def ban_vocab_mask(ids, vocab: int):
    """``(vocab,)`` bool mask of the banned ids inside the vocabulary (a request's static
    ban: ignore_eos's eos ids, suppress_tokens)."""
    keep = [int(t) for t in ids if 0 <= int(t) < vocab]
    mask = mx.zeros((vocab,), dtype=mx.bool_)
    if keep:
        mask = mask.at[mx.array(keep, dtype=mx.int32)].add(True)
    return mask


WARM_ROWS = (48, 64)  # copy windows past 32 rows: their verify kernels compile at load


def warm_verify(lm) -> list[int]:
    """Compile the fast tree's verify kernels for the wide copy windows at load, so the
    first long request does not pay the Metal compiles (a first 48-row window cost 32K cold
    decode 188 -> 163 tok/s, copy48-1022). Runs the windows on a private 64-token cache and
    drops them; returns the widths run."""
    from yunshu_engine.arch.qwen35.dflash_plan import FastShape

    widths = [w for w in WARM_ROWS if w <= tv.FAST_MAX_ROWS]
    if not widths:
        return []
    cache = lm.make_cache()
    lm(mx.zeros((1, 64), dtype=mx.int32), cache=cache)
    mx.eval([c.state for c in cache])
    if not tv.lane_ready(lm, cache):
        return []
    for width in widths:
        parents = mx.arange(-1, width - 1, dtype=mx.int32)
        shape = FastShape(parents, width - 1, is_chain=True)
        res = tv.tree_forward(lm, mx.zeros((1, width), dtype=mx.int32), shape, cache)
        mx.eval(res.hidden)
        tv.tree_abort(cache, res)
    return widths


def rounds(
    model,
    draft,
    cache,
    hidden,
    *,
    first_bonus,
    max_tokens,
    sampler,
    token_dtype=mx.int32,
    _chain=None,
    **options,
):
    """Measured deep15 proposal recipe, keeping the target's cache transaction."""
    import time

    from mlx_vlm.models.qwen3_5 import language as q35

    from yunshu_engine.arch.qwen35 import dflash_tree as dt
    from yunshu_engine.arch.qwen35 import mtp_lane
    from yunshu_engine.arch.qwen35.dflash_context import context_window
    from yunshu_engine.arch.qwen35.dflash_plan import (
        FastShape,
        graft_copy,
        remap_landed,
        reorder,
        search_tree,
    )
    from yunshu_engine.blocks import linear as lane_linear
    from yunshu_engine.constrained_spec import current_request, tree_ban, tree_penalty
    from yunshu_engine.copy_drafter import CopyDrafter
    from yunshu_engine.copy_graft import (
        GraftBudget,
        longest_verified_path,
        plan_tree_graft,
    )
    from yunshu_engine.keyed_sampling import KeyedSampler, tree_target_rows
    from yunshu_engine.spec_metrics import record as _record_speculative_round
    from yunshu_engine.spec_schedule import NodeBudget

    keyed = sampler if isinstance(sampler, KeyedSampler) else None
    request = current_request()
    penalty = tree_penalty(request)
    banned = tree_ban(request)
    ban_ids = sorted(banned) if banned is not None else None
    ban_mask = None
    logger.info(
        "DFlash fast verification: keyed=%s logprobs=%s penalty=%s",
        keyed is not None,
        bool(request is not None and request.logprobs),
        penalty is not None,
    )

    lm = getattr(model, "language_model", model)
    # one attention-cache growth per 2048 decoded rows, not one (a full copy) per 256
    tv.reserve_decode(cache, max_tokens + tv.FAST_MAX_ROWS + 1)
    private = prepare(draft)
    target_ids = list(draft.config.target_layer_ids)
    draft_cache = draft.reset(model)
    view_of = getattr(private, "view_of", None)
    fast_draft = view_of(draft) if view_of is not None else draft
    # 7 or 15 nodes (8 / 16 rows): at 128K 8 -> 12 rows costs +11.5 ms (a second 8-token
    # attention group) and 12 -> 16 only +1.4 (tf110 1021f row cost)
    budget = NodeBudget(15, prior=dt.PRIOR, widths=(7, 15))

    profile_sync = bool(settings.get("YUNSHU_DEBUG_TREE_PROFILE"))
    draft_vocab = getattr(draft, "_draft_vocab", None)
    prof = {"rounds": 0, "draft": 0.0, "verify": 0.0, "commit": 0.0, "nodes": 0}
    context = mtp_lane._STATE["context"]
    # the fast tree's copy rounds run to its own width (FAST_MAX_ROWS) once the lane takes
    # full 32-row copies; the chain verify keeps the lane's 32
    copy_rows = mtp_lane.copy_rows_for_model(lm)
    if copy_rows >= 32:
        copy_rows = tv.FAST_MAX_ROWS
    copy = CopyDrafter(max_draft=copy_rows - 1) if copy_rows >= 3 else None
    if copy is not None:
        copy.extend(context)
        copy.extend([first_bonus])
    graft_budget = GraftBudget()
    graft_stats = dict(
        rounds=0,
        proposed=0,
        accepted=0,
        extra_accepted=0,
        matches=0,
        rows=0,
        ms=0.0,
        first_rows=0,
    )
    keep = context_window(draft)
    logger.info(
        "DFlash drafter context: %d prompt-hidden positions (window %s, target KV %s)",
        int(hidden.shape[1]) if hasattr(hidden, "shape") else 0,
        keep,
        context_length(lm, cache),
    )
    skipped = 0
    from yunshu_engine.arch.qwen35 import dflash_apc_window as apc_window

    decode_tail = (
        apc_window.DecodeTail(
            hidden, context_length(lm, cache) or 0, keep, len(target_ids)
        )
        if keep is not None
        and hidden is not None
        and settings.get("YUNSHU_NEXT_TURN_PREFILL") == "decode"
        else None
    )
    apc_window.finish_decode(None)
    # The drafter context in GPU-positioned rings (dflash_ring), so the
    # next round's draft can be queued behind the verify. Only where the request cannot reach
    # the chain handoff (it takes the vendor draft cache).
    ring = None
    prebuilt = None
    if (
        keep is not None
        and hidden is not None
        and (context_length(lm, cache) or 0) + max_tokens < CONTEXT_LIMIT
    ):
        from yunshu_engine.arch.qwen35 import dflash_ring
        from yunshu_engine.arch.qwen35.dflash_plan import walk_gpu

        # the proposal rows read every slot: a round's widest append (the 32-row window
        # or a 33-row path) beside the window, not more (2 * keep + 64 cost +1.2 ms GPU
        # per round, tf110 1021r2)
        ring = dflash_ring.Ring(fast_draft, keep + 64, keep)
        rows = int(hidden.shape[1])
        if rows > keep:  # the vendor crop: positions still count the dropped rows
            ring.pos = mx.array([rows - keep], dtype=mx.int32)
            hidden = hidden[:, rows - keep :]
        ring.append(
            fast_draft, hidden, mx.array([int(hidden.shape[1])], dtype=mx.int32)
        )
        hidden = None
    verifier = Verifier(q35._EXACT_SPECULATIVE_VERIFIER)
    bonus = int(first_bonus)
    emitted = 1
    # A tool-call guide (constrained_spec.invariant_guide): free text runs the tree and
    # copy rounds unmasked; a round stops at the token that opens a call, and the call's
    # rows run as a chain with the guide's masks (forced or copied proposals).
    guide = mtp_lane._STATE["guide"]
    if guide is not None:
        from yunshu_engine.constrained_spec import forced_tokens, target_rows

        guide.feed(bonus)
    # A round's tokens reach the consumer once the next round's verify graph is on the GPU,
    # so the consumer's host time (detokenize, stop checks, streaming) overlaps the verify
    # instead of leaving the GPU idle. ``emitted`` counts decided tokens, held ones included.
    held: list = []

    def release(outside=None):
        # ``outside``: the lane-sum flag the consumer ran with before (a round sets it)
        t_yield = time.perf_counter()
        inside = lane_linear.sum_reuse_enabled()
        if outside is not None:
            lane_linear.set_sum_reuse(outside)
        try:
            for token in held:
                yield token, None
        finally:
            if outside is not None:
                lane_linear.set_sum_reuse(inside)
        held.clear()
        prof["yield"] = prof.get("yield", 0.0) + (time.perf_counter() - t_yield) * 1000

    # A round's cache commit is built after the next round's draft is dispatched: the drafter
    # reads only its own cache and the captured hidden rows, so its GPU work covers the host
    # time of building the commit. The commit is in the graph before the next verify reads
    # the cache, and before any exit.
    pending: list = []

    def commit_pending():
        if pending:
            result, path = pending.pop()
            t_c = time.perf_counter()
            tv.tree_commit(lm, cache, result, path)
            mx.async_eval([c.state for c in cache if hasattr(c, "state")])
            gpu_window.mark("commit_sent")
            if emitted > 1:
                prof["m_tree_commit"] = (
                    prof.get("m_tree_commit", 0.0) + (time.perf_counter() - t_c) * 1000
                )

    def committed_length():
        if pending:
            result, path = pending[0]
            return result.n0 + len(path)
        return context_length(lm, cache)

    try:
        while emitted < max_tokens:
            current = committed_length() + 1 if _chain is not None else 0
            if _chain is not None and (
                not live_eligible(current) or emitted >= GENERATED_LIMIT
            ):
                from yunshu_engine.arch.qwen35.dflash_copy import resume_chain

                decode_tail = None  # the chain's rows are not tracked
                commit_pending()
                yield from release()
                for entry in draft_cache:
                    entry.offset += skipped
                yield from resume_chain(
                    _chain,
                    model,
                    draft,
                    cache,
                    hidden,
                    copy=copy,
                    draft_cache=draft_cache,
                    first_bonus=bonus,
                    max_tokens=max_tokens - emitted + 1,
                    sampler=sampler,
                    token_dtype=token_dtype,
                    **options,
                )
                return
            previous_sums = lane_linear.sum_reuse_enabled()
            lane_linear.set_sum_reuse(True)
            try:
                started = time.perf_counter()
                room = (
                    round_room(current, max_tokens - emitted, emitted)
                    if _chain is not None
                    else max_tokens - emitted
                )
                n = budget.choose(max(0, room - 1))
                if hidden is None and ring is None:
                    n = 0  # a promoted row: the first round is plain and captures hidden states
                ready, prebuilt = prebuilt, None
                appended = False
                grafted = []
                graft_rows = 0
                masked = guide is not None and guide.constrained
                graft_enabled = (
                    copy is not None
                    and copy_rows > 16
                    and n > 0
                    and not masked
                    and not first_round(emitted)
                )
                if masked:
                    proposals = forced_tokens(guide, min(15, room - 1))
                    if len(proposals) < 2 and copy is not None:
                        proposals = copy.draft(min(15, copy.max_draft, room - 1))
                    copied = proposals
                    n = len(copied)
                    guide.lane_rounds += 1
                else:
                    # A copy round needs no drafter and verifies a chain: it stays the choice
                    # whenever the copier proposes. Wide (> 16 row) copy chains only on a
                    # confident match; a graft hedges the model tree with a match the copier
                    # alone would not bet a round on (2026-10-20: grafting every match in
                    # place of copy rounds cost -5.6% on 32K code).
                    copied = (
                        copy.draft(min(copy.max_draft, room - 1))
                        if copy is not None
                        else []
                    )
                    if copied and (
                        first_round(emitted)
                        or copy.last_match < copy.cfg.confident_match
                    ):
                        copied = copied[:15]
                if masked:
                    window = mx.array([[bonus, *copied]], dtype=token_dtype)
                    parents = mx.arange(-1, n, dtype=mx.int32)
                    shape = FastShape(parents, n, is_chain=True)
                elif copied:
                    n = len(copied)
                    window = mx.array([[bonus, *copied]], dtype=token_dtype)
                    parents = mx.arange(-1, n, dtype=mx.int32)
                    shape = FastShape(parents, n, is_chain=True)
                elif n:
                    gpu_window.mark("lattice_start")
                    if ring is not None:
                        if ready is None:
                            anchor = mx.array([bonus], dtype=mx.int32)
                            ready = dt.lattice_from_hidden(
                                fast_draft,
                                dflash_ring.draft_hidden(fast_draft, ring, anchor, 15),
                                anchor,
                                keyed=keyed,
                                penalty=penalty,
                                committed=emitted,
                            )
                        lattice = ready
                    else:
                        if skipped:
                            for entry in draft_cache:
                                entry.offset += skipped
                            skipped = 0
                        lattice = dt.compute_lattice_gpu(
                            fast_draft,
                            bonus,
                            hidden,
                            draft_cache,
                            15,
                            keyed=keyed,
                            penalty=penalty,
                            committed=emitted,
                        )
                    gpu_window.mark("search_start")
                    tokens, parents = search_tree(lattice, n)
                    if profile_sync:
                        mx.eval(
                            tokens, parents
                        )  # drafter GPU time lands in the draft stage
                        commit_pending()
                        tv.PROFILE["search_disp"] = (
                            tv.PROFILE.get("search_disp", 0.0) + gpu_window.stage_end()
                        )
                    else:
                        # Start the drafter on the GPU now: it runs while this thread builds
                        # the last round's commit and the ~1750-dispatch verify graph,
                        # instead of the GPU idling until that graph is evaluated.
                        mx.async_eval(tokens, parents)
                        gpu_window.mark("draft_sent")
                        commit_pending()
                    if graft_enabled:
                        graft_room = min(copy_rows - 1 - n, room - 1 - n)
                        proposal = copy.lookup(n + graft_room) if graft_room > 0 else []
                        if proposal and copy.last_match >= copy.cfg.min_match:
                            graft_stats["matches"] += 1
                            grafted, graft_rows = plan_tree_graft(
                                proposal, n, graft_budget, room - 1
                            )
                            graft_rows = min(graft_rows, graft_room)
                            if graft_rows <= 0:
                                grafted = []
                        if grafted:
                            tokens, parents = graft_copy(
                                tokens, parents, grafted, graft_rows
                            )
                    tokens, parents, ranks = reorder(tokens, parents)
                    window = mx.concatenate(
                        [mx.array([bonus], dtype=token_dtype), tokens]
                    )[None]
                    shape = FastShape(
                        parents, max(15, n + graft_rows), original_ranks=ranks
                    )
                    hidden = None
                else:
                    parents = mx.array([-1], dtype=mx.int32)
                    shape = FastShape(parents, 0, is_chain=True)
                    window = mx.array([[bonus]], dtype=token_dtype)
                if first_round(emitted):
                    graft_stats["first_rows"] = int(window.size)
                gpu_window.mark("drafted")
                commit_pending()  # copy, guided and plain rounds: no drafter to cover it
                t_drafted = time.perf_counter()
                result = tv.tree_forward(
                    lm, window, shape, cache, target_ids, verifier=verifier
                )
                try:
                    if masked:
                        # the serial path's target rows: mask, normalize, argmax
                        target, _ = target_rows(
                            lm.speculative_logits_from_hidden(result.hidden),
                            guide.plan(copied, n + 1),
                            emitted,
                            keyed,
                        )
                        target = target.reshape(-1)
                    elif (
                        keyed is not None
                        or penalty is not None
                        or (request is not None and request.logprobs)
                    ):
                        target, probs = tree_target_rows(
                            lm.speculative_logits_from_hidden(result.hidden),
                            shape,
                            emitted,
                            keyed,
                            request,
                            penalty,
                            window,
                        )
                    elif ban_ids is not None:
                        # the serial mask (banned ids to -inf), then the greedy argmax
                        logits = lm.speculative_logits_from_hidden(result.hidden)
                        vocab = int(logits.shape[-1])
                        if ban_mask is None or int(ban_mask.shape[0]) != vocab:
                            ban_mask = ban_vocab_mask(ban_ids, vocab)
                        neg = mx.array(float("-inf"), logits.dtype)
                        target = mx.argmax(mx.where(ban_mask, neg, logits), axis=-1)
                    else:
                        target = lm.speculative_argmax_from_hidden(result.hidden)
                    packed = pack_readback(
                        target, window, parents, shape.original_ranks
                    )
                    mx.async_eval(packed)
                    gpu_window.mark("verify_sent")
                    # the consumer may stop here (GeneratorExit): the window is dropped below
                    yield from release(previous_sums)
                    gpu_window.mark("consumer_done")
                    if (
                        ring is not None
                        and not grafted
                        and guide is None
                        and not copied
                    ):
                        # the next round's context and draft, from the GPU's own walk. Not
                        # after a copy round: copy rounds run in streaks, and a draft the
                        # next copy round drops cost 32K code -2.8% (tf110 1021r3)
                        path_g, count_g, bonus_g = walk_gpu(
                            window, shape.parents_array(), target
                        )
                        rows_g = mx.take(
                            mx.concatenate(result.captured, axis=-1), path_g, axis=1
                        )
                        ring.append(fast_draft, rows_g, count_g)
                        appended = True
                        prebuilt = dt.lattice_from_hidden(
                            fast_draft,
                            dflash_ring.draft_hidden(fast_draft, ring, bonus_g, 15),
                            bonus_g,
                            keyed=keyed,
                            penalty=penalty,
                            committed=emitted + count_g,
                        )
                        mx.async_eval(prebuilt.cands, prebuilt.unary, prebuilt.anchor)
                        gpu_window.mark("prebuilt")
                    target_ids_row, window_ids, parent_ids, ranks = unpack_readback(
                        packed.tolist(),
                        int(target.size),
                        int(window.size),
                        int(parents.size),
                        shape.original_ranks is not None,
                    )
                except BaseException:
                    tv.tree_abort(cache, result)
                    raise
                t_verified = time.perf_counter()
                gpu_window.mark("readback")
                path = (
                    longest_verified_path(window_ids, parent_ids, target_ids_row)
                    if grafted
                    else dt.walk(window_ids, parent_ids, target_ids_row)
                )
                new_tokens = [window_ids[row] for row in path[1:]] + [
                    target_ids_row[path[-1]]
                ]
                if request is not None and request.logprobs:
                    request.record(
                        probs[mx.array(path, dtype=mx.int32)],
                        new_tokens[: max_tokens - emitted],
                    )
                if penalty is not None:
                    # a serial run feeds the old bonus and every accepted draft
                    penalty.commit_tokens([window_ids[row] for row in path])
                if guide is not None:
                    # rows after a call-opening token were not masked: that token ends
                    # the round as its bonus (it is the unmasked target of the row before)
                    kept = guide.advance(new_tokens)
                    if kept < len(new_tokens):
                        new_tokens = new_tokens[:kept]
                        path = path[:kept]
                if n:
                    _record_speculative_round(
                        draft, len(path) - 1, n + graft_rows, parents=parent_ids
                    )
                t_m1 = time.perf_counter()
                pending.append((result, path))
                t_m2 = time.perf_counter()
                captured = mx.concatenate(result.captured, axis=-1)[
                    :, mx.array(path, dtype=mx.int32)
                ]
                if decode_tail is not None:
                    decode_tail.add(captured, len(path))
                if ring is None:
                    hidden = (
                        captured
                        if hidden is None
                        else mx.concatenate([hidden, captured], axis=1)
                    )
                elif not appended:  # grafted or guided: the host's path
                    ring.append(
                        fast_draft, captured, mx.array([len(path)], dtype=mx.int32)
                    )
                t_m3 = time.perf_counter()
                if copied:
                    copy.observe_copy(n, len(path) - 1)
                    if ring is None and keep is not None and hidden.shape[1] > keep:
                        dropped = int(hidden.shape[1]) - keep
                        hidden = hidden[:, dropped:]
                        skipped += dropped
                elif copy is not None:
                    copy.observe_model(len(new_tokens))
                if graft_enabled:
                    copy_accepted = 0
                    for token, proposed in zip(new_tokens[:-1], grafted, strict=False):
                        if token != proposed:
                            break
                        copy_accepted += 1
                    extra_accepted = sum(
                        1 for row in path[1:] if ranks is not None and ranks[row] > n
                    )
                    round_ms = (t_m3 - started) * 1000
                    shared_accepted = copy_accepted - extra_accepted
                    graft_budget.observe(
                        shared_accepted if grafted else 0,
                        graft_rows if grafted else 0,
                        copy_accepted if grafted else len(new_tokens) - 1,
                        round_ms,
                        tokens=len(new_tokens),
                    )
                    if grafted:
                        graft_stats["rounds"] += 1
                        graft_stats["proposed"] += graft_rows
                        graft_stats["accepted"] += copy_accepted
                        graft_stats["extra_accepted"] += extra_accepted
                        graft_stats["rows"] += int(window.size)
                        graft_stats["ms"] += round_ms
                landed = [row - 1 for row in path[1:]]
                if ranks is not None:
                    landed = [r for r in remap_landed(landed, ranks) if r < n]
                t_done = time.perf_counter()
                gpu_window.tick()
                if emitted > 1:
                    prof["rounds"] += 1
                    prof["nodes"] += int(window.size) - 1
                    prof["draft"] += (t_drafted - started) * 1000
                    prof["verify"] += (t_verified - t_drafted) * 1000
                    prof["commit"] += (t_done - t_verified) * 1000
                    for key, a_, b_ in (
                        ("m_walk_record", t_verified, t_m1),
                        ("m_hidden", t_m2, t_m3),
                        ("m_copy_landed", t_m3, t_done),
                    ):
                        prof[key] = prof.get(key, 0.0) + (b_ - a_) * 1000
                if logger.isEnabledFor(logging.DEBUG):
                    # one line per round, for replaying round kinds against the output
                    logger.debug(
                        "DFlash round: at=%d kind=%s rows=%d accepted=%d match=%d ms=%.2f",
                        emitted,
                        "copy" if copied else "graft" if grafted else "model",
                        int(window.size),
                        len(new_tokens),
                        copy.last_match if copy is not None else -1,
                        (t_done - started) * 1000,
                    )
                observe_budget(
                    budget,
                    copied or grafted,
                    n,
                    landed,
                    (t_done - started) * 1000,
                    first=emitted == 1,
                )
                bonus = new_tokens[-1]
                if draft_vocab is not None:
                    draft_vocab.learn(new_tokens)
            finally:
                lane_linear.set_sum_reuse(previous_sums)
            if hidden is not None:  # the next draft's input, gathered meanwhile
                mx.async_eval(hidden)
            gpu_window.mark("round_done")
            new_tokens = new_tokens[: max_tokens - emitted]
            if copy is not None:
                copy.extend(new_tokens)
            if copied and new_tokens:
                draft.copy_total_rounds = getattr(draft, "copy_total_rounds", 0) + 1
                draft.copy_total_tokens = getattr(draft, "copy_total_tokens", 0) + len(
                    new_tokens
                )
            opening = emitted == 1
            held.extend(new_tokens)
            emitted += len(new_tokens)
            if opening:
                # the reply's first round reaches the consumer at once: its first visible
                # text is the time to first token (+6 ms on 32K code warm, yv 1021y12)
                yield from release()
        commit_pending()
        yield from release()
    finally:
        # a stop / eos closes this generator too: the window still ends at the cache
        # (store_decode_window checks the lengths match)
        apc_window.finish_decode(decode_tail)
        # a failure between a round and the next draft: keep the decided tokens
        if pending:
            try:
                commit_pending()
            except Exception:  # noqa: BLE001
                logger.exception(
                    "DFlash: committing the last round after a failure failed"
                )
        logger.info(
            "DFlash suffix graft engagement: copy_rounds=%d proposed=%d accepted=%d extra_accepted=%d matches=%d verify_rows=%d round_ms=%.3f first_round_rows=%d",
            graft_stats["rounds"],
            graft_stats["proposed"],
            graft_stats["accepted"],
            graft_stats["extra_accepted"],
            graft_stats["matches"],
            graft_stats["rows"],
            graft_stats["ms"],
            graft_stats["first_rows"],
        )
        if prof["rounds"]:
            r = prof["rounds"]
            logger.info(
                "DFlash round profile: %d rounds, %.1f nodes/round, draft %.2f ms, verify %.2f ms, commit+host %.2f ms",
                r,
                prof["nodes"] / r,
                prof["draft"] / r,
                prof["verify"] / r,
                prof["commit"] / r,
            )
            logger.info(
                "DFlash host between rounds: consumer (yield) %.2f ms/round; commit parts %s",
                prof.get("yield", 0.0) / r,
                {k: round(v / r, 3) for k, v in prof.items() if k.startswith("m_")},
            )
            from yunshu_engine.arch.qwen35 import tree_verify as _tv

            if _tv.PROFILE.get("rounds"):
                n = _tv.PROFILE.pop("rounds")
                logger.info(
                    "Tree verify stage profile (%d rounds, ms/round): %s",
                    n,
                    {k: round(v / n, 2) for k, v in sorted(_tv.PROFILE.items())},
                )
                _tv.PROFILE.clear()
                _tv.PROFILE["rounds"] = 0
            logger.info(
                "DFlash budget state: p=%s cycle_ms=%s",
                [round(x, 2) for x in budget.p],
                {
                    n: round(budget._median(v), 1)
                    for n, v in sorted(budget.samples.items())
                },
            )
        hidden = None
        draft_cache = None


def first_round(emitted: int) -> bool:
    """The round the first visible token waits for (the prefill bonus is usually the
    reasoning marker): it never pays for a second 16-row block, neither a wide copy chain
    nor a graft (each cost ~+17 ms warm TTFT at 32K code)."""
    return emitted == 1


def supported(lm, draft):
    """The same wide, dense 27B Q4 lane certified by the serving A/B (a miss is counted)."""
    from yunshu_engine import fallbacks

    ok = _supported(lm, draft)
    if not ok:
        fallbacks.record("dflash_fast_unsupported", "27B Q4 wide lane not available")
    return ok


def _supported(lm, draft):
    from yunshu_engine.arch.qwen35.dflash_context import context_window
    from yunshu_engine.blocks.linear import LaneLinear
    from yunshu_engine.kernels.tensorfold import lane_qmm

    if (
        not hasattr(draft, "candidate_selector")
        or getattr(draft.config, "block_size", None) != 8
    ):
        return False
    if (
        callable(getattr(draft, "prepare_target_hidden", None))
        or context_window(draft) is None
    ):
        return False
    if (
        lane_qmm._resolve_variant() != "m5"
        or not tv.supported(lm)
        or not tv.lane_projections(lm)
    ):
        return False
    layers = getattr(getattr(lm, "model", None), "layers", ())
    if len(layers) != 64 or layers[0].input_layernorm.weight.size != 5120:
        return False
    projections = [
        module for _, module in lm.named_modules() if isinstance(module, LaneLinear)
    ]
    return (
        bool(projections)
        and sum(module.bits == 4 for module in projections) > len(projections) // 2
        and all(
            module.bits in (4, 5) and module.group_size == 64 for module in projections
        )
    )


def eligible(lm, draft, cache, kwargs, *, guided=False):
    """Admit by live context; request output budgets do not predict cost. ``guided``: the
    request's tool-call guide is masked here (constrained_spec.invariant_guide)."""
    from yunshu_engine.arch.qwen35 import mtp_lane
    from yunshu_engine.constrained_spec import current_request, tree_penalty
    from yunshu_engine.keyed_sampling import KeyedSampler, tree_supported

    request = current_request()
    position_sensitive = (
        isinstance(kwargs.get("sampler"), KeyedSampler)
        or bool(request is not None and request.logprobs)
        or tree_penalty(request) is not None
    )
    context = mtp_lane._STATE["context"]
    return bool(
        tree_supported(kwargs.get("sampler"), kwargs.get("greedy_sampling", True))
        and (mtp_lane._STATE["guide"] is None or guided)
        and context is not None
        and kwargs.get("draft_block_size") in (None, 8)
        and mtp_lane.copy_rows_for_model(lm) in (16, 32)
        and tv.lane_ready(lm, cache)
        and (length := context_length(lm, cache)) is not None
        and live_eligible(length + 1)
        # The upstream handoff starts its generation indices at one and does not
        # publish tree probability reports. Keep these requests on chain from the
        # start if their budget could reach that boundary.
        and (
            not position_sensitive
            or live_eligible(length + int(kwargs.get("max_tokens") or 0))
        )
        and supported(lm, draft)
    )
