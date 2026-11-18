# Upstream (derived): jundot/omlx (Apache-2.0) omlx/patches/qwen35_gdn_prework.py @ a98d8c8c (prework_source)
"""Transaction-local GDN helpers for the certified DFlash fast tree.

The gate calculations and replay retain tree_verify's exact arithmetic. Gate
arrays live in the current TreeResult, rather than a global id-keyed cache.
"""

import hashlib
import logging
from typing import Any

import mlx.core as mx

from yunshu_engine.arch.qwen35 import tree_verify as tv
from yunshu_engine.arch.qwen35.kernels import gdn_replay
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


_KERNELS: dict[str, Any] = {}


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


WIDE_G, WIDE_B = gdn_replay.WIDE_G, gdn_replay.WIDE_B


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
    return y, gdn_replay.GdnRows(k, v, a, b, g, beta)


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
        from yunshu_engine.kernels import arming, swiglu_xsum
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
            or (arming.stock_rows() and x.shape[0] * x.shape[1] > arming.stock_rows())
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
