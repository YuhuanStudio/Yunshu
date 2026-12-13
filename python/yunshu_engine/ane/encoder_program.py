# Upstream (derived): incoai/splash 1.4.0 (Apache-2.0) runtime/ops/AneFfn.cpp, runtime/ane/Program.mm -- original
# encoder program builders on the same MIL idioms and native/mil.py's Blob / surface helpers (no 1:1 file).
"""MIL text for transformer-encoder layers on the native ANE (CPU-only builder).

Channel-major [C, T] surfaces (T = tokens). fp16 weights, fp16 activations: lossy versus a
bf16/fp32 GPU run, so any use is a user option. Constraints from public ANE work (Orion,
maderix): no concat, no `gelu` op (tanh form), no conv bias=, named transpose flags.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .native.mil import Blob, surface_type


@dataclass
class LayerWeights:
    """All matrices are [out, in]; vectors are [n]. bk may be None (Whisper)."""

    ln1_g: np.ndarray
    ln1_b: np.ndarray
    wq: np.ndarray
    bq: np.ndarray
    wk: np.ndarray
    bk: np.ndarray | None
    wv: np.ndarray
    bv: np.ndarray
    wo: np.ndarray
    bo: np.ndarray
    ln2_g: np.ndarray
    ln2_b: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray


def encoder_program(
    layers: list[LayerWeights],
    tokens: int,
    heads: int,
    *,
    pre_ln: bool,
    eps: float = 1e-5,
    final_ln: tuple[np.ndarray, np.ndarray] | None = None,
    pre_scale: float = 1.0,
    masked: bool = False,
) -> tuple[str, bytes]:
    """pre_ln: Whisper/GPT style (x + attn(ln(x))); else BERT post-LN (ln(x + attn(x))).

    pre_scale shrinks activations before the variance square (fp16 overflow guard); it is
    undone exactly since LN is scale-invariant apart from eps, which is scaled with it.
    """
    c = layers[0].wq.shape[1]
    if c % heads or tokens <= 0:
        raise ValueError("bad encoder dims")
    d = c // heads
    blob = Blob()
    lines: list[str] = []
    n = [0]

    def tn(h, w):
        return f"tensor<fp16, [1, 1, {h}, {w}]>"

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
        h, w = value.shape
        name = fresh(p)
        off = blob.add(value)
        emit(
            name,
            (1, 1, h, w),
            f'const()[name = string("{name}"), val = {tn(h, w)}'
            f'(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({off})))]',
        )
        return name

    def linear(x, w, b, out_c, scale=1.0):
        w = np.asarray(w, np.float32) * scale
        wn = const("w", w)
        y = emit(
            fresh("mm"),
            (1, 1, out_c, tokens),
            f"matmul(transpose_x = bool(false), transpose_y = bool(false), x = {wn}, y = {x})",
        )
        # a matmul output must not feed reshape directly (ANE compiler rejects it): always add a bias
        # (a missing key bias gets a constant: it is softmax-invariant, and a zero bias is folded away)
        bz = (
            np.full(out_c, 0.0625, np.float32)
            if b is None
            else np.asarray(b, np.float32) * scale
        )
        bn = const("b", bz)
        return emit(fresh("ba"), (1, 1, out_c, tokens), f"add(x = {y}, y = {bn})")

    def ln(x, g, b):
        s = emit(
            fresh("ls"), (1, 1, c, tokens), f"mul(x = {x}, y = fp16({pre_scale:.8f}))"
        )
        mean = emit(
            fresh("mu"),
            (1, 1, 1, tokens),
            f"reduce_mean(x = {s}, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))",
        )
        xc = emit(fresh("xc"), (1, 1, c, tokens), f"sub(x = {s}, y = {mean})")
        sq = emit(fresh("sq"), (1, 1, c, tokens), f"mul(x = {xc}, y = {xc})")
        var = emit(
            fresh("va"),
            (1, 1, 1, tokens),
            f"reduce_mean(x = {sq}, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))",
        )
        ve = emit(
            fresh("ve"),
            (1, 1, 1, tokens),
            f"add(x = {var}, y = fp16({max(eps * pre_scale**2, 1e-6):.8f}))",
        )
        rs = emit(
            fresh("rs"), (1, 1, 1, tokens), f"rsqrt(x = {ve}, epsilon = fp16(0.00001))"
        )
        nrm = emit(fresh("nr"), (1, 1, c, tokens), f"mul(x = {xc}, y = {rs})")
        gm = emit(
            fresh("gm"), (1, 1, c, tokens), f"mul(x = {nrm}, y = {const('g', g)})"
        )
        return emit(
            fresh("bt"), (1, 1, c, tokens), f"add(x = {gm}, y = {const('lb', b)})"
        )

    def attention(x, lw):
        scale = 1.0 / np.sqrt(d)
        q = linear(x, lw.wq, lw.bq, c, scale)
        k = linear(x, lw.wk, lw.bk, c)
        v = linear(x, lw.wv, lw.bv, c)

        def split(t):
            return emit(
                fresh("sp"),
                (1, heads, d, tokens),
                f"reshape(x = {t}, shape = tensor<int32, [4]>([1, {heads}, {d}, {tokens}]))",
            )

        qh, kh, vh = split(q), split(k), split(v)
        sc = emit(
            fresh("sc"),
            (1, heads, tokens, tokens),
            f"matmul(transpose_x = bool(true), transpose_y = bool(false), x = {qh}, y = {kh})",
        )
        if masked:
            sc = emit(fresh("sm"), (1, heads, tokens, tokens), f"add(x = {sc}, y = mt)")
        pr = emit(
            fresh("pr"),
            (1, heads, tokens, tokens),
            f"softmax(x = {sc}, axis = int32(3))",
        )
        cx = emit(
            fresh("cx"),
            (1, heads, d, tokens),
            f"matmul(transpose_x = bool(false), transpose_y = bool(true), x = {vh}, y = {pr})",
        )
        flat = emit(
            fresh("fl"),
            (1, 1, c, tokens),
            f"reshape(x = {cx}, shape = tensor<int32, [4]>([1, 1, {c}, {tokens}]))",
        )
        return linear(flat, lw.wo, lw.bo, c)

    def mlp(x, lw):
        hidden = lw.w1.shape[0]
        h = linear(x, lw.w1, lw.b1, hidden)
        # tanh-approx GELU: 0.5*h*(1+tanh(0.79788456*(h+0.044715*h^3)))
        h2 = emit(fresh("h2"), (1, 1, hidden, tokens), f"mul(x = {h}, y = {h})")
        h3 = emit(fresh("h3"), (1, 1, hidden, tokens), f"mul(x = {h2}, y = {h})")
        t1 = emit(
            fresh("t1"), (1, 1, hidden, tokens), f"mul(x = {h3}, y = fp16(0.044715))"
        )
        t2 = emit(fresh("t2"), (1, 1, hidden, tokens), f"add(x = {h}, y = {t1})")
        t3 = emit(
            fresh("t3"), (1, 1, hidden, tokens), f"mul(x = {t2}, y = fp16(0.7978846))"
        )
        th = emit(fresh("th"), (1, 1, hidden, tokens), f"tanh(x = {t3})")
        tp = emit(fresh("tp"), (1, 1, hidden, tokens), f"add(x = {th}, y = fp16(1))")
        hh = emit(fresh("hh"), (1, 1, hidden, tokens), f"mul(x = {h}, y = fp16(0.5))")
        g = emit(fresh("ge"), (1, 1, hidden, tokens), f"mul(x = {hh}, y = {tp})")
        return linear(g, lw.w2, lw.b2, c)

    def add(a, b):
        return emit(fresh("ad"), (1, 1, c, tokens), f"add(x = {a}, y = {b})")

    st, strides = surface_type(c, tokens)
    x = emit("xt", (1, 1, c, tokens), "tensor_buffer_to_tensor<ios17>(input = x)")
    if masked:
        # additive key mask surface [T(query), T(key)]: 0 keep, -1e4 drop (inputs: mask, x)
        emit(
            "mt",
            (1, 1, tokens, tokens),
            "tensor_buffer_to_tensor<ios17>(input = a_mask)",
        )
    for lw in layers:
        if pre_ln:
            x = add(x, attention(ln(x, lw.ln1_g, lw.ln1_b), lw))
            x = add(x, mlp(ln(x, lw.ln2_g, lw.ln2_b), lw))
        else:
            x = ln(add(x, attention(x, lw)), lw.ln1_g, lw.ln1_b)
            x = ln(add(x, mlp(x, lw)), lw.ln2_g, lw.ln2_b)
    if final_ln is not None:
        x = ln(x, *final_ln)
    lines.append(
        f"        {st} y = tensor_to_tensor_buffer<ios17>(input = {x}, "
        "interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
        f"strides = tensor<int64, [4]>({strides}));"
    )
    mst, _ = surface_type(tokens, tokens)
    sig = f"{mst} a_mask, {st} x" if masked else f"{st} x"
    mil = (
        "program(1.3)\n{\n"
        + f"    func main<ios18>({sig}) {{\n"
        + "\n".join(lines)
        + "\n    } -> (y);\n}\n"
    )
    return mil, blob.finish()


def reference_layer(
    x: np.ndarray, lw: LayerWeights, heads: int, *, pre_ln: bool, eps: float
):
    """fp32 numpy reference, x is [T, C] (tanh-GELU to match the ANE program)."""
    t, c = x.shape
    d = c // heads

    def ln(v, g, b):
        m = v.mean(-1, keepdims=True)
        s = ((v - m) ** 2).mean(-1, keepdims=True)
        return (v - m) / np.sqrt(s + eps) * g + b

    def attn(v):
        q = v @ lw.wq.T + lw.bq
        k = v @ lw.wk.T + (0 if lw.bk is None else lw.bk)
        vv = v @ lw.wv.T + lw.bv
        sp = lambda a: a.reshape(t, heads, d).transpose(1, 0, 2)  # noqa: E731
        s = sp(q) @ sp(k).transpose(0, 2, 1) / np.sqrt(d)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = (s @ sp(vv)).transpose(1, 0, 2).reshape(t, c)
        return o @ lw.wo.T + lw.bo

    def mlp(v):
        h = v @ lw.w1.T + lw.b1
        h = 0.5 * h * (1 + np.tanh(0.7978846 * (h + 0.044715 * h**3)))
        return h @ lw.w2.T + lw.b2

    if pre_ln:
        x = x + attn(ln(x, lw.ln1_g, lw.ln1_b))
        return x + mlp(ln(x, lw.ln2_g, lw.ln2_b))
    x = ln(x + attn(x), lw.ln1_g, lw.ln1_b)
    return ln(x + mlp(x), lw.ln2_g, lw.ln2_b)
