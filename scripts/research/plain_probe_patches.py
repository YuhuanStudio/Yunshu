"""Throwaway A/B probes for the one-row plain decode step (monkeypatches, never shipped): which engine kernel
choice costs how many tok/s. Each probe changes arithmetic order only (a quality-gate matter, not a bit-identity one).

  qmm   one-row LaneLinear calls run MLX's stock quantized matmul on an untiled copy of the weight
  sdpa  one-row, one-token attention runs mx.fast.scaled_dot_product_attention on the slot's keys
  nolane the loader keeps every projection a stock QuantizedLinear (no lane conversion)
  nolse greedy draw takes argmax(logits) instead of argmax(logits - logsumexp(logits))
"""

from __future__ import annotations

import sys
from collections.abc import Callable

PROBES = (
    "qmm",
    "sdpa",
    "nolse",
    "nolane",
    "census",
    "bakedcensus",
    "chunk64",
    "chunk128",
    "chunk256",
    "qmvstock",
)
CENSUS: dict[str, int] = {}


def apply(names: list[str]) -> None:
    for n in names:
        if n not in PROBES:
            sys.exit(f"unknown probe {n}")
        {
            "qmm": _qmm,
            "sdpa": _sdpa,
            "nolse": _nolse,
            "nolane": _nolane,
            "census": _census,
            "bakedcensus": _census_baked,
            "qmvstock": _qmvstock,
            "chunk64": lambda: _chunk(64),
            "chunk128": lambda: _chunk(128),
            "chunk256": lambda: _chunk(256),
        }[n]()


def _qmm() -> None:
    import mlx.core as mx

    from yunshu_engine.blocks import linear as lin

    orig: Callable = lin.LaneLinear.__call__
    stock: dict[int, tuple] = {}

    def call(self, x):
        if x.size == self.input_dims and x.dtype == mx.bfloat16:
            st = stock.get(id(self))
            if st is None:
                st = stock[id(self)] = tuple(mx.contiguous(a) for a in self.stock())
                mx.eval(st)
            y = mx.quantized_matmul(
                x.reshape(1, -1),
                *st,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
            if "bias" in self:
                y = y + self["bias"]
            return y.reshape(*x.shape[:-1], self.output_dims)
        return orig(self, x)

    lin.LaneLinear.__call__ = call


def _sdpa() -> None:
    import mlx.core as mx

    from yunshu_engine.kernels import ragged_attention as ra

    orig = ra.ragged_decode_attention

    def attn(
        queries,
        keys,
        values,
        lengths,
        scale,
        max_length=None,
        k_scales=None,
        v_scales=None,
        impl="auto",
        row_lengths=None,
        slots=None,
    ):
        if (
            queries.shape[0] == 1
            and queries.shape[2] == 1
            and k_scales is None
            and row_lengths is not None
            and max_length is not None
        ):
            # one row in slot 0 (the probe's single request): all max_length keys are visible to the one token
            k = keys[0:1, :, :max_length]
            v = values[0:1, :, :max_length]
            return mx.fast.scaled_dot_product_attention(queries, k, v, scale=scale)
        return orig(
            queries,
            keys,
            values,
            lengths,
            scale,
            max_length,
            k_scales,
            v_scales,
            impl,
            row_lengths,
            slots,
        )

    ra.ragged_decode_attention = attn
    from yunshu_engine.round_driver import batch as rb

    if hasattr(rb, "ra"):
        rb.ra.ragged_decode_attention = attn


def _nolse() -> None:
    import mlx.core as mx

    orig = mx.logsumexp

    def lse(a, *x, **k):
        # the greedy draw's normaliser only: a full-vocab row (the sampler's), not the router's
        if a.ndim == 2 and a.shape[-1] > 100_000:
            return mx.zeros((*a.shape[:-1], 1), dtype=a.dtype)
        return orig(a, *x, **k)

    mx.logsumexp = lse


def _nolane() -> None:
    from yunshu_engine.blocks import linear as lin

    lin.convert = lambda language_model, *, skip=(): {"converted": 0, "skipped": []}


def _census() -> None:
    """Count LaneLinear calls per (out, in, one-row?, vector kernel?) over the run."""
    import mlx.core as mx

    from yunshu_engine.blocks import linear as lin
    from yunshu_engine.kernels import lane_qmv

    orig = lin.LaneLinear.__call__

    def call(self, x):
        one = self._one
        row = x.size == self.input_dims
        vec = bool(row and one is not None and getattr(one, "qmv_sk", None) is not None)
        key = f"{self.output_dims}x{self.input_dims} one_row={row} vector={vec} tiled={self.tiled} bf16={x.dtype == mx.bfloat16} sk={self.sk}"
        CENSUS[key] = CENSUS.get(key, 0) + 1
        return orig(self, x)

    lin.LaneLinear.__call__ = call
    _ = lane_qmv

    import sys

    from yunshu_engine.kernels.tensorfold import lane_qmm

    for name in ("lane_matmul", "lane_matmul_one"):
        real = getattr(lane_qmm, name)

        def wrap(*a, _real=real, _name=name, **k):
            f = sys._getframe(1)
            who = f"{f.f_code.co_filename.rsplit('/', 1)[-1]}:{f.f_code.co_name}"
            w = a[2] if _name == "lane_matmul_one" else a[1]
            key = f"LANEKERNEL {_name} N={int(w.shape[0])} rows={int(a[0].size // a[0].shape[-1])} from {who}"
            CENSUS[key] = CENSUS.get(key, 0) + 1
            return _real(*a, **k)

        setattr(lane_qmm, name, wrap)


def _census_baked() -> None:
    """Count every lane kernel launch (``_Baked.__call__``) per (kernel, N, K, three caller frames)."""
    import sys

    from yunshu_engine.kernels.tensorfold import lane_qmm

    real = lane_qmm._Baked.__call__

    def call(self, *, template=(), **kw):
        t = dict(template)
        chain = []
        f = sys._getframe(1)
        for _ in range(4):
            if f is None:
                break
            chain.append(
                f"{f.f_code.co_filename.rsplit('/', 1)[-1]}:{f.f_code.co_name}"
            )
            f = f.f_back
        key = f"BAKED {self.base} N={t.get('N')} K={t.get('K')} " + " < ".join(chain)
        CENSUS[key] = CENSUS.get(key, 0) + 1
        return real(self, template=template, **kw)

    lane_qmm._Baked.__call__ = call


def _chunk(ck: int) -> None:
    """The ragged attention kernels' split-K chunk (template argument CK)."""
    from yunshu_engine.kernels import ragged_attention as ra

    ra.CHUNK = ck


def _qmvstock() -> None:
    """Flash-Next: the one-row GDN projections (``OneRowQmv``, a custom kernel that claims stock qmv_fast's bits) run MLX's own quantized matmul."""
    import mlx.core as mx

    from yunshu_engine.kernels.omlx import row_exact_qmv as rq

    class StockOneRow:
        __slots__ = ("w", "s", "b", "bits", "gs")

        def __init__(self, weight, scales, biases, bits, group_size, dtype, rps):
            self.w, self.s, self.b = weight, scales, biases
            self.bits, self.gs = bits, group_size

        def __call__(self, x):
            return mx.quantized_matmul(
                x,
                self.w,
                self.s,
                self.b,
                transpose=True,
                group_size=self.gs,
                bits=self.bits,
            )

    rq.OneRowQmv = StockOneRow
