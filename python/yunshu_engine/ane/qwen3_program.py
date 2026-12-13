# Upstream (derived): incoai/splash 1.4.0 (Apache-2.0) runtime/ops/AneFfn.cpp, runtime/ane/Program.mm -- original
# Qwen3 decoder program builders on the MIL conventions and native/mil.py's Blob / surface helpers (no 1:1 file).
"""MIL text for Qwen3 decoder layers on the native ANE (CPU-only builder).

Channel-major [C, T] surfaces (T = tokens, several sequences may be packed into one call: the additive mask input is
block-diagonal causal and the RoPE tables carry each sequence's own positions). fp16 weights and activations: lossy against a
bf16 GPU run, so any use is a user option. Same op limits as encoder_program (no concat, no named transpose of a matmul
output feeding a reshape, no bias-free matmul into a reshape).

Inputs, in this order: ``a_mask`` [T, T], ``b_cos`` [HD, T], ``c_sin`` [HD, T], ``x`` [C, T]. Output ``y`` [C, T] is the
residual stream after the last layer of this program; the caller applies the final RMSNorm and picks the last token (a
small CPU job), so a stack of layers can be split over several programs.

Design points, each checked by ``reference_layer`` on the same weights:
- RMSNorm computes x*pre_scale before the squares (fp16 overflow guard; Qwen3's residual stream carries activations in the
  thousands) and cancels it exactly (eps is scaled with it).
- GQA without a repeat op: the k and v projection rows are replicated per query head in the weights (+2 projections' worth of
  weight bytes per layer, no extra op on the device).
- RoPE needs rotate-half, a permutation with a sign: one constant [HD, HD] matrix multiplied per head (a matmul with a
  broadcast batch). If the device compiler rejects the broadcast, the fallback is folding R into extra projection rows (exact, since
  the per-head RMS is permutation invariant) at +33% weight bytes; not built until a pilot needs it.
- A matmul output may not feed a reshape directly, so every projection that does gets a non-zero constant bias and the
  program removes it again where it matters (k: softmax-invariant; v: subtracted through the o_proj bias; q: ``sub`` of the
  same constant).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .native.mil import Blob, surface_type


@dataclass
class Qwen3Layer:
    """Matrices are [out, in]; vectors are [n]."""

    in_norm: np.ndarray
    post_norm: np.ndarray
    q_norm: np.ndarray  # [HD]
    k_norm: np.ndarray  # [HD]
    wq: np.ndarray  # [NH*HD, C]
    wk: np.ndarray  # [NKV*HD, C]
    wv: np.ndarray  # [NKV*HD, C]
    wo: np.ndarray  # [C, NH*HD]
    gate: np.ndarray  # [FF, C]
    up: np.ndarray  # [FF, C]
    down: np.ndarray  # [C, FF]


def rotate_half_matrix(hd: int) -> np.ndarray:
    """R with (R @ t) = [-t[hd/2:], t[:hd/2]] for a head vector t."""
    h = hd // 2
    r = np.zeros((hd, hd), np.float32)
    r[:h, h:] = -np.eye(h)
    r[h:, :h] = np.eye(h)
    return r


def rope_tables(positions: np.ndarray, hd: int, theta: float = 1_000_000.0):
    """cos / sin as [HD, T] (rotate-half convention) for the given token positions."""
    inv = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    fr = np.outer(positions.astype(np.float64), inv)
    emb = np.concatenate([fr, fr], axis=1)
    return np.cos(emb).T.astype(np.float32), np.sin(emb).T.astype(np.float32)


def packed_causal_mask(lengths: list[int], tokens: int) -> np.ndarray:
    """Additive [T, T] mask: causal inside each packed sequence, nothing across sequences, padding rows see themselves."""
    m = np.full((tokens, tokens), -1e4, np.float32)
    o = 0
    for n in lengths:
        m[o : o + n, o : o + n] = np.triu(np.full((n, n), -1e4, np.float32), 1)
        o += n
    for i in range(o, tokens):
        m[i, i] = 0.0
    return m


def packed_positions(lengths: list[int], tokens: int) -> np.ndarray:
    pos = np.zeros(tokens, np.int64)
    o = 0
    for n in lengths:
        pos[o : o + n] = np.arange(n)
        o += n
    return pos


def qwen3_program(
    layers: list[Qwen3Layer],
    tokens: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    eps: float = 1e-6,
    pre_scale: float = 1.0 / 32.0,
    bias: float = 0.0625,
    scales: list[dict] | None = None,
    w8: bool = False,
    tap: str | None = None,
    rope_tile: bool = False,
    skip: frozenset[
        str
    ] = frozenset(),  # probes only: drop 'rope', 'qknorm', 'qsub', 'attn' or 'mlp' to localise a device failure
) -> tuple[str, bytes]:
    if heads % kv_heads or tokens <= 0 or head_dim % 2:
        raise ValueError("bad Qwen3 dims")
    c = layers[0].wq.shape[1]
    nh, hd, rep = heads, head_dim, heads // kv_heads
    qc = nh * hd
    blob = Blob()
    lines: list[str] = []
    n = [0]

    def emit(name, shape4, expr):
        lines.append(
            f"        tensor<fp16, [{', '.join(map(str, shape4))}]> {name} = {expr};"
        )
        return name

    def fresh(p):
        n[0] += 1
        return f"{p}{n[0]}"

    def const(p, value):
        value = np.asarray(value, dtype=np.float16)
        if value.ndim == 1:
            value = value[:, None]
        if not np.isfinite(value).all():
            raise ValueError("nonfinite weights")
        lead = value.shape[0] if value.ndim == 3 else 1
        h, w = value.shape[-2:]
        name = fresh(p)
        off = blob.add(value)
        emit(
            name,
            (1, lead, h, w),
            f'const()[name = string("{name}"), val = tensor<fp16, [1, {lead}, {h}, {w}]>'
            f'(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({off})))]',
        )
        return name

    class _TapError(
        Exception
    ):  # the program ends at the tapped tensor: nothing after it is emitted (dead ops break the compiler)
        pass

    def reg(name, tensor, kind="flat"):
        if tap == name:
            raise _TapError(tensor, kind)

    unit = 1.0 / 128.0

    def qconst(p, w):
        """Symmetric per-output-row int8 weights: the int8 codes (dequantised on the device with a fixed unit) and the per-row fp16
        scale that the caller multiplies in after the matmul. Half the weight bytes a pass streams; lossy (a user option)."""
        w = np.asarray(w, np.float32)
        row = np.maximum(np.abs(w).max(axis=1, keepdims=True) / 127.0, 2.0**-24)
        codes = np.clip(np.rint(w / row), -127, 127).astype(np.int8)
        h, wd = codes.shape
        name = fresh(p)
        off = blob.add(codes)
        lines.append(
            f'        tensor<int8, [1, 1, {h}, {wd}]> {name}q = const()[name = string("{name}q"), val = tensor<int8, [1, 1, {h}, {wd}]>'
            f'(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({off})))];'
        )
        emit(name, (1, 1, h, wd), f"dequantize(input = {name}q, scale = fp16({unit}))")
        return name, (row / unit).astype(
            np.float32
        )  # real weight = code * row = deq * (row / unit)

    def matmul_w(x, w, out_c):
        """x -> W x as fp16 or int8-dequantised weights."""
        if not w8:
            return emit(
                fresh("mm"),
                (1, 1, out_c, tokens),
                f"matmul(transpose_x = bool(false), transpose_y = bool(false), x = {const('w', w)}, y = {x})",
            )
        wn, row_scale = qconst("w", w)
        y = emit(
            fresh("mm"),
            (1, 1, out_c, tokens),
            f"matmul(transpose_x = bool(false), transpose_y = bool(false), x = {wn}, y = {x})",
        )
        return emit(
            fresh("rs"),
            (1, 1, out_c, tokens),
            f"mul(x = {y}, y = {const('rsc', row_scale)})",
        )

    def proj(x, w, out_c, b=None, plain=False):
        """matmul + a constant bias add (a bare matmul output must not feed a reshape; ``plain`` omits the add: a probe)."""
        y = matmul_w(x, w, out_c)
        if plain:
            return y
        bv = (
            np.full(out_c, bias if b is None else b, np.float32)
            if np.isscalar(b) or b is None
            else b
        )
        return emit(
            fresh("ba"), (1, 1, out_c, tokens), f"add(x = {y}, y = {const('b', bv)})"
        )

    def rms(x, g, ch, groups=None, ps=None):
        """RMSNorm over the channel axis; ``groups`` = (heads, head_dim) normalises each head's slice of a [1, H, HD, T] tensor."""
        ps = pre_scale if ps is None else ps
        shape = (1, 1, ch, tokens) if groups is None else (1, groups, ch, tokens)
        red = (1, 1, 1, tokens) if groups is None else (1, groups, 1, tokens)
        s = emit(fresh("rs"), shape, f"mul(x = {x}, y = fp16({ps:.8f}))")
        sq = emit(fresh("sq"), shape, f"mul(x = {s}, y = {s})")
        ms = emit(
            fresh("ms"),
            red,
            f"reduce_mean(x = {sq}, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))",
        )
        ve = emit(
            fresh("ve"),
            red,
            f"add(x = {ms}, y = fp16({max(eps * ps**2, 1e-6):.8f}))",
        )
        rr = emit(fresh("rr"), red, f"rsqrt(x = {ve}, epsilon = fp16(0.00001))")
        nr = emit(fresh("nr"), shape, f"mul(x = {s}, y = {rr})")
        return emit(fresh("gm"), shape, f"mul(x = {nr}, y = {const('g', g)})")

    def heads_of(x, nheads):
        return emit(
            fresh("hs"),
            (1, nheads, hd, tokens),
            f"reshape(x = {x}, shape = tensor<int32, [4]>([1, {nheads}, {hd}, {tokens}]))",
        )

    rmat = rotate_half_matrix(hd)
    st, strides = surface_type(c, tokens)
    x = emit("xt", (1, 1, c, tokens), "tensor_buffer_to_tensor<ios17>(input = x)")
    emit("mt", (1, 1, tokens, tokens), "tensor_buffer_to_tensor<ios17>(input = a_mask)")
    emit("ct", (1, 1, hd, tokens), "tensor_buffer_to_tensor<ios17>(input = b_cos)")
    emit("sn", (1, 1, hd, tokens), "tensor_buffer_to_tensor<ios17>(input = c_sin)")
    # rope_tile: one explicit [1, H, HD, HD] copy per head instead of a broadcast batch (+H*HD*HD*2 bytes per layer)
    rconst = const("rot", np.tile(rmat[None], (nh, 1, 1)) if rope_tile else rmat)
    scale = 1.0 / np.sqrt(hd)

    def head_rope(t, nheads):
        """t [1, H, HD, T] -> t*cos + rotate_half(t)*sin."""
        a = emit(fresh("rc"), (1, nheads, hd, tokens), f"mul(x = {t}, y = ct)")
        rt = emit(
            fresh("rt"),
            (1, nheads, hd, tokens),
            f"matmul(transpose_x = bool(false), transpose_y = bool(false), x = {rconst}, y = {t})",
        )
        b = emit(fresh("rn"), (1, nheads, hd, tokens), f"mul(x = {rt}, y = sn)")
        return emit(fresh("ro"), (1, nheads, hd, tokens), f"add(x = {a}, y = {b})")

    def rep_rows(w):
        """[NKV*HD, C] -> [NH*HD, C], each kv head's rows repeated for its ``rep`` query heads."""
        kvh = w.shape[0] // hd
        return np.repeat(w.reshape(kvh, hd, -1), rep, axis=0).reshape(qc, -1)

    def _attention(lw, x, sc):
        h = rms(x, lw.in_norm, c, ps=sc.get("in"))
        reg("h1", h)
        wq = np.asarray(lw.wq, np.float32)
        wk = rep_rows(np.asarray(lw.wk, np.float32))
        wv = rep_rows(np.asarray(lw.wv, np.float32))
        plain = "qsub" in skip
        # the constant bias only keeps the device compiler from fusing matmul into reshape; it is removed again before the norm
        q = proj(h, wq, qc, plain=plain)
        k = proj(
            h, wk, qc, plain=plain
        )  # the k bias would pass through the per-head norm: removed too
        if not plain:
            for name, t in (("q", q), ("k", k)):
                t2 = emit(
                    fresh(name + "s"),
                    (1, 1, qc, tokens),
                    f"sub(x = {t}, y = {const(name + 'b', np.full(qc, bias, np.float32))})",
                )
                if name == "q":
                    q = t2
                else:
                    k = t2
        v = proj(h, wv, qc)  # the v bias is removed through the o_proj bias
        reg("q", q)
        reg("k", k)
        reg("v", v)
        qh, kh = heads_of(q, nh), heads_of(k, nh)
        if "qknorm" not in skip:
            qh = rms(qh, lw.q_norm * scale, hd, groups=nh, ps=sc.get("q"))
            kh = rms(kh, lw.k_norm, hd, groups=nh, ps=sc.get("k"))
        vh = heads_of(v, nh)
        reg("qn", qh, "heads")
        reg("kn", kh, "heads")
        if "rope" not in skip:
            qh, kh = head_rope(qh, nh), head_rope(kh, nh)
        reg("qr", qh, "heads")
        reg("kr", kh, "heads")
        sc = emit(
            fresh("sc"),
            (1, nh, tokens, tokens),
            f"matmul(transpose_x = bool(true), transpose_y = bool(false), x = {qh}, y = {kh})",
        )
        sc = emit(fresh("sm"), (1, nh, tokens, tokens), f"add(x = {sc}, y = mt)")
        reg("sc", sc, "scores")
        pr = emit(
            fresh("pr"), (1, nh, tokens, tokens), f"softmax(x = {sc}, axis = int32(3))"
        )
        reg("pr", pr, "scores")
        cx = emit(
            fresh("cx"),
            (1, nh, hd, tokens),
            f"matmul(transpose_x = bool(false), transpose_y = bool(true), x = {vh}, y = {pr})",
        )
        flat = emit(
            fresh("fl"),
            (1, 1, qc, tokens),
            f"reshape(x = {cx}, shape = tensor<int32, [4]>([1, 1, {qc}, {tokens}]))",
        )
        reg("ctx", flat)
        wo = np.asarray(lw.wo, np.float32)
        ob = -(
            wo @ np.full(qc, bias, np.float32)
        )  # undo the v bias (probabilities sum to 1)
        out = emit(
            fresh("ad"), (1, 1, c, tokens), f"add(x = {x}, y = {proj(flat, wo, c, ob)})"
        )
        reg("attn", out)
        return out

    def _mlp(lw, x, sc):
        h = rms(x, lw.post_norm, c, ps=sc.get("post"))
        g = proj(h, np.asarray(lw.gate, np.float32), lw.gate.shape[0], 0.0)
        u = proj(h, np.asarray(lw.up, np.float32), lw.up.shape[0], 0.0)
        ff = lw.gate.shape[0]
        sg = emit(fresh("sg"), (1, 1, ff, tokens), f"sigmoid(x = {g})")
        si = emit(fresh("si"), (1, 1, ff, tokens), f"mul(x = {g}, y = {sg})")
        gu = emit(fresh("gu"), (1, 1, ff, tokens), f"mul(x = {si}, y = {u})")
        return emit(
            fresh("ad"),
            (1, 1, c, tokens),
            f"add(x = {x}, y = {proj(gu, np.asarray(lw.down, np.float32), c, 0.0)})",
        )

    tapped = None
    try:
        for li, lw in enumerate(layers):
            sc = scales[li] if scales else {}
            if "attn" not in skip:
                x = _attention(lw, x, sc)
            if "mlp" not in skip:
                x = _mlp(lw, x, sc)
    except _TapError as t:
        tapped = t.args
    if tap is not None:
        if tapped is None:
            raise ValueError(f"unknown tap {tap!r}")
        name, kind = tapped
        if kind == "heads":
            name = emit(
                fresh("tp"),
                (1, 1, qc, tokens),
                f"reshape(x = {name}, shape = tensor<int32, [4]>([1, 1, {qc}, {tokens}]))",
            )
            tap_c = qc
        elif kind == "scores":
            name = emit(
                fresh("tp"),
                (1, 1, nh * tokens, tokens),
                f"reshape(x = {name}, shape = tensor<int32, [4]>([1, 1, {nh * tokens}, {tokens}]))",
            )
            tap_c = nh * tokens
        else:
            tap_c = {"h1": c, "attn": c}.get(tap, qc)
        x = name
        st, strides = surface_type(tap_c, tokens)
    lines.append(
        f"        {st} y = tensor_to_tensor_buffer<ios17>(input = {x}, "
        "interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
        f"strides = tensor<int64, [4]>({strides}));"
    )
    mt, _ = surface_type(tokens, tokens)
    ht, _ = surface_type(hd, tokens)
    xt_in, _ = surface_type(c, tokens)
    mil = (
        "program(1.3)\n{\n"
        + f"    func main<ios18>({mt} a_mask, {ht} b_cos, {ht} c_sin, {xt_in} x) {{\n"
        + "\n".join(lines)
        + "\n    } -> (y);\n}\n"
    )
    return mil, blob.finish()


def tap_channels(
    tap: str, channels: int, heads: int, head_dim: int, tokens: int
) -> int:
    return {
        "h1": channels,
        "attn": channels,
        "sc": heads * tokens,
        "pr": heads * tokens,
    }.get(tap, heads * head_dim)


def input_shapes(tokens: int, channels: int, head_dim: int) -> list[tuple[int, int]]:
    """The NativeSession input surfaces, in the program's argument order."""
    return [
        (tokens, tokens),
        (head_dim, tokens),
        (head_dim, tokens),
        (channels, tokens),
    ]


def site_scale(absmax: float, limit: float = 250.0, margin: float = 1.5) -> float:
    """fp16 pre-scale of one RMSNorm input: its largest element times the scale stays under ``limit`` / ``margin`` (the square must stay
    below 65504 on the device) and tiny activations are blown up instead of flushed (fp16 has an absolute floor around 6e-5)."""
    return float(np.clip(limit / (margin * max(absmax, 1e-6)), 2.0**-8, 2.0**8))


def calibrate_scales(
    layers, x, mask, cos, sin, heads, kv_heads, head_dim, eps=1e-6
) -> list[dict]:
    """Per-layer RMSNorm pre-scales from the host fp32 forward of a calibration batch ``x`` [T, C]: the four norm inputs of every layer
    (block input, q before its head norm, k before its head norm, post-attention residual)."""
    hd = head_dim
    out = []
    for lw in layers:
        in_abs = float(np.abs(x).max())
        h = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * lw.in_norm
        q_abs = float(np.abs(h @ lw.wq.T).max())
        k_abs = float(np.abs(h @ lw.wk.T).max())
        y = reference_layer(x, lw, mask, cos, sin, heads, kv_heads, hd, eps)
        # the post-attention residual is not exposed by reference_layer: recompute it
        x_mid = _post_attention(x, lw, mask, cos, sin, heads, kv_heads, hd, eps)
        out.append(
            {
                "in": site_scale(in_abs),
                "q": site_scale(q_abs),
                "k": site_scale(k_abs),
                "post": site_scale(float(np.abs(x_mid).max())),
            }
        )
        x = y
    return out


# ── fp32 numpy reference (x is [T, C]) ────────────────────────────────────────


def _post_attention(x, lw, mask, cos, sin, heads, kv_heads, head_dim, eps=1e-6):
    return reference_layer(
        x, lw, mask, cos, sin, heads, kv_heads, head_dim, eps, stop="attention"
    )


def reference_layer(
    x, lw: Qwen3Layer, mask, cos, sin, heads, kv_heads, head_dim, eps=1e-6, stop=None
):
    """cos / sin are [HD, T]; mask is the additive [T, T]. ``stop="attention"`` returns the residual after the attention block."""
    t, c = x.shape
    hd, rep = head_dim, heads // kv_heads

    def rms(v, g):
        return v / np.sqrt((v * v).mean(-1, keepdims=True) + eps) * g

    def rot(a):  # a [H, T, HD]
        h = hd // 2
        rh = np.concatenate([-a[..., h:], a[..., :h]], axis=-1)
        return a * cos.T[None] + rh * sin.T[None]

    h = rms(x, lw.in_norm)
    q = rms((h @ lw.wq.T).reshape(t, heads, hd), lw.q_norm).transpose(1, 0, 2)
    k = rms((h @ lw.wk.T).reshape(t, kv_heads, hd), lw.k_norm).transpose(1, 0, 2)
    v = (h @ lw.wv.T).reshape(t, kv_heads, hd).transpose(1, 0, 2)
    k, v = np.repeat(k, rep, 0), np.repeat(v, rep, 0)
    q, k = rot(q), rot(k)
    s = q @ k.transpose(0, 2, 1) / np.sqrt(hd) + mask[None]
    s = np.exp(s - s.max(-1, keepdims=True))
    s /= s.sum(-1, keepdims=True)
    o = (s @ v).transpose(1, 0, 2).reshape(t, heads * hd)
    x = x + o @ lw.wo.T
    if stop == "attention":
        return x
    h = rms(x, lw.post_norm)
    g = h @ lw.gate.T
    return x + (g / (1 + np.exp(-g)) * (h @ lw.up.T)) @ lw.down.T


def reference_taps(
    x,
    lw: Qwen3Layer,
    mask,
    cos,
    sin,
    heads,
    kv_heads,
    head_dim,
    eps=1e-6,
    bias=0.0625,
    skip=frozenset(),
):
    """fp32 numpy intermediates of the first attention block in the layouts of ``qwen3_program(tap=...)`` ([channels, T])."""
    t, c = x.shape
    hd, rep = head_dim, heads // kv_heads
    scale = 1.0 / np.sqrt(hd)

    def rms(v, g):
        return v / np.sqrt((v * v).mean(-1, keepdims=True) + eps) * g

    def rep_rows(w):
        return np.repeat(w.reshape(kv_heads, hd, -1), rep, axis=0).reshape(
            heads * hd, -1
        )

    h = rms(x, lw.in_norm)
    q = h @ lw.wq.T
    k = h @ rep_rows(lw.wk).T
    v = h @ rep_rows(lw.wv).T
    qn = rms(q.reshape(t, heads, hd), lw.q_norm * scale).transpose(
        1, 0, 2
    )  # [H, T, HD]
    kn = rms(k.reshape(t, heads, hd), lw.k_norm).transpose(1, 0, 2)
    if (
        "qknorm" in skip
    ):  # the program's probe variant: no head norm (and no folded attention scale)
        qn = q.reshape(t, heads, hd).transpose(1, 0, 2)
        kn = k.reshape(t, heads, hd).transpose(1, 0, 2)

    def rot(a):
        half = hd // 2
        return (
            a * cos.T[None]
            + np.concatenate([-a[..., half:], a[..., :half]], -1) * sin.T[None]
        )

    qr, kr = (qn, kn) if "rope" in skip else (rot(qn), rot(kn))
    sc = qr @ kr.transpose(0, 2, 1) + mask[None]
    pr = np.exp(sc - sc.max(-1, keepdims=True))
    pr /= pr.sum(-1, keepdims=True)
    vh = v.reshape(t, heads, hd).transpose(1, 0, 2)
    ctx = (pr @ vh).transpose(1, 0, 2).reshape(t, heads * hd)

    def heads_flat(a):  # [H, T, HD] -> [H*HD, T]
        return a.transpose(0, 2, 1).reshape(heads * hd, t)

    return {
        "h1": h.T,
        "q": q.T,
        "k": k.T,
        "v": (v + bias).T,
        "qn": heads_flat(qn),
        "kn": heads_flat(kn),
        "qr": heads_flat(qr),
        "kr": heads_flat(kr),
        "sc": sc.reshape(heads * t, t),
        "pr": pr.reshape(heads * t, t),
        "ctx": (
            ctx + bias
        ).T,  # the program keeps the v bias on the context (removed through the o_proj bias)
        "attn": (x + ctx @ lw.wo.T).T,
    }
