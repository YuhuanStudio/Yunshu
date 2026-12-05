"""Op parity (P-025): a kernel's output against a stock reference on fixed random inputs, as pure comparison + a registry of ops.

``compare`` is plain numpy (CPU-testable); each op in ``OPS`` imports MLX and the kernel lazily, so only a run on the device pays for it.
An op returns a list of ``Case``: a name, the reference output, the kernel output, and the bound the pair must meet
(``bit`` = bit-identical, else ``max_nmse``). A device that cannot run the kernel raises ``Unsupported`` (the cell is N/A with the reason named).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np


class Unsupported(Exception):  # noqa: N818
    """This device or checkpoint class cannot run the kernel under test."""


@dataclass
class Case:
    name: str
    ref: Any
    cand: Any
    bit: bool = False
    max_nmse: float = 1e-6
    info: dict | None = (
        None  # extra evidence stored with the case (peak memory, shapes)
    )


def nmse(ref: np.ndarray, cand: np.ndarray) -> float:
    """Sum of squared error over the sum of squares of the reference (0 for a bit-identical pair; inf for a NaN/shape mismatch)."""
    r, c = np.asarray(ref, dtype=np.float64), np.asarray(cand, dtype=np.float64)
    if r.shape != c.shape or not (np.isfinite(r).all() and np.isfinite(c).all()):
        return float("inf")
    den = float((r * r).sum())
    num = float(((r - c) ** 2).sum())
    return 0.0 if num == 0.0 else (num / den if den > 0 else float("inf"))


def compare(case: Case) -> dict:
    r, c = np.asarray(case.ref), np.asarray(case.cand)
    bit = bool(r.shape == c.shape and np.array_equal(r, c))
    e = nmse(r, c)
    ok = bit if case.bit else e <= case.max_nmse
    return {
        "case": case.name,
        "nmse": e,
        "bit_equal": bit,
        "bound": "bit" if case.bit else case.max_nmse,
        "ok": bool(ok),
        **({"info": case.info} if case.info else {}),
    }


def _np(x) -> np.ndarray:
    import mlx.core as mx

    return np.array(x.astype(mx.float32))


def op_attn_prefill() -> list[Case]:
    """The BQ32 prefill attention kernel against stock causal SDPA (its docstring: output equals stock MLX)."""
    import mlx.core as mx

    from yunshu_engine.kernels import attn_prefill as ap

    if not ap.supported_device():
        raise Unsupported("the prefill attention kernel needs an M5-class device")
    out = []
    for rows, keys, h, hk in (
        (1024, 1024, 8, 2),
        (1056, 1056, 8, 2),
        (1024, 2048, 4, 4),
    ):
        mx.random.seed(rows + keys)
        q = mx.random.normal((1, h, rows, ap.BD)).astype(mx.bfloat16)
        k = mx.random.normal((1, hk, keys, ap.BD)).astype(mx.bfloat16)
        v = mx.random.normal((1, hk, keys, ap.BD)).astype(mx.bfloat16)
        mask = "causal"
        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=ap._SCALE, mask=mask)
        got = ap.attend(q, k, v)
        mx.eval(ref, got)
        out.append(
            Case(
                f"rows{rows}_keys{keys}_h{h}_{hk}",
                _np(ref),
                _np(got),
                bit=False,
                max_nmse=1e-5,
            )
        )
    return out


def op_quant_kv() -> list[Case]:
    """QuantRowCache against mlx-lm's QuantizedKVCache (same quantizer) and against the unquantized K/V (the lossy bound per width)."""
    import mlx.core as mx
    from mlx_lm.models.cache import QuantizedKVCache

    from yunshu_engine.kernels import quant_kv as qk

    bounds = {8: 1e-4, 4: 5e-2}
    out = []
    for bits, bound in bounds.items():
        mx.random.seed(bits)
        k = mx.random.normal((1, 2, 160, 128)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, 160, 128)).astype(mx.bfloat16)
        ours = qk.QuantRowCache(bits)
        ours.update_and_fetch(
            k[..., :100, :], v[..., :100, :]
        )  # an append, not a one-shot quantize
        kd, vd = ours.update_and_fetch(k[..., 100:, :], v[..., 100:, :])
        stock = QuantizedKVCache(group_size=qk.GROUP_SIZE, bits=bits)
        sk, sv = stock.update_and_fetch(k, v)
        skd = mx.dequantize(
            *cast(tuple[Any, Any, Any], sk), group_size=qk.GROUP_SIZE, bits=bits
        )
        svd = mx.dequantize(
            *cast(tuple[Any, Any, Any], sv), group_size=qk.GROUP_SIZE, bits=bits
        )
        mx.eval(kd, vd, skd, svd)
        out.append(Case(f"bits{bits}_k_vs_mlxlm", _np(skd), _np(kd), bit=True))
        out.append(Case(f"bits{bits}_v_vs_mlxlm", _np(svd), _np(vd), bit=True))
        out.append(Case(f"bits{bits}_k_vs_fp", _np(k), _np(kd), max_nmse=bound))
    return out


def op_sgate_rowwise() -> list[Case]:
    """The installed row-invariant shared-expert gate: close to the stock quantized gate, and a row's bits do not depend on M (installed via ``install``)."""
    import mlx.core as mx
    import mlx.nn as nn

    from yunshu_engine.kernels import sgate_rowwise as sg

    mx.random.seed(7)
    lin = nn.QuantizedLinear(512, 1, bias=False, group_size=64, bits=4)
    lin.weight = mx.random.randint(0, 2**31 - 1, lin.weight.shape).astype(
        lin.weight.dtype
    )
    lm = type("LM", (), {})()
    layer = type("L", (), {})()
    layer.mlp = type("M", (), {})()
    layer.mlp.shared_expert_gate = lin
    lm.model = type("Mo", (), {})()
    lm.model.layers = [layer]
    if sg.install(lm) != 1 or not isinstance(
        layer.mlp.shared_expert_gate, sg.RowwiseGate
    ):
        raise AssertionError("sgate_rowwise.install did not wrap the gate")
    gate = layer.mlp.shared_expert_gate
    x = mx.random.normal((512, 512)).astype(mx.bfloat16)
    full = gate(x)
    out = [Case("close_to_stock_m512", _np(lin(x)), _np(full), max_nmse=1e-3)]
    for m in (1, 3, 8, 16):
        out.append(
            Case(f"row_invariant_m{m}", _np(full[:m]), _np(gate(x[:m])), bit=True)
        )
    mx.eval(full)
    return out


def op_sdpa_chunk() -> list[Case]:
    """Query-row chunked SDPA against the stock call on a pre-NAX GPU (P-058: the YUNSHU_SDPA_CHUNK bitwise A/B), with both peak memories."""
    import mlx.core as mx
    from mlx_lm.models.base import scaled_dot_product_attention as stock

    from yunshu_engine.kernels import gpu_probe
    from yunshu_engine.kernels import sdpa_chunk as sc

    if not gpu_probe.caps().pre_nax:
        raise Unsupported(
            "the chunked fallback is only the stock arithmetic on a pre-NAX (M1-M4) GPU"
        )
    out = []
    budget = (
        32 << 20
    )  # small, so a 2048-row chunked prefill is split into several dispatches
    for head_dim, q_len, kv_len, mask_kind in (
        (256, 2048, 6144, "causal"),
        (256, 1536, 4096, "array"),
        (512, 1024, 3072, "causal"),
    ):
        mx.random.seed(head_dim + q_len)
        q = mx.random.normal((1, 8, q_len, head_dim)).astype(mx.bfloat16)
        k = mx.random.normal((1, 2, kv_len, head_dim)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, kv_len, head_dim)).astype(mx.bfloat16)
        scale = head_dim**-0.5
        mask: Any = "causal"
        if mask_kind == "array":
            mask = (
                mx.arange(kv_len - q_len, kv_len)[:, None] >= mx.arange(kv_len)[None, :]
            )
        mx.eval(q, k, v)
        mx.reset_peak_memory()
        ref = stock(q, k, v, None, scale, mask)
        mx.eval(ref)
        peak_stock = mx.get_peak_memory()
        mx.reset_peak_memory()
        got = sc.chunked_sdpa(stock, q, k, v, None, scale, mask, budget=budget)
        mx.eval(got)
        peak_chunk = mx.get_peak_memory()
        out.append(
            Case(
                f"d{head_dim}_q{q_len}_kv{kv_len}_{mask_kind}",
                _np(ref),
                _np(got),
                bit=mask_kind
                # a causal string mask is built differently inside stock MLX: ulp-level, 2e-8 NMSE measured on M3
                == "array",
                max_nmse=1e-6,
                info={
                    "peak_stock_mb": round(peak_stock / 1e6),
                    "peak_chunked_mb": round(peak_chunk / 1e6),
                    "chunks": -(-q_len // sc.rows_per_chunk(q, k, budget)),
                },
            )
        )
    return out


OPS: dict[str, Callable[[], list[Case]]] = {
    "sdpa_chunk": op_sdpa_chunk,
    "attn_prefill": op_attn_prefill,
    "quant_kv": op_quant_kv,
    "sgate_rowwise": op_sgate_rowwise,
}
