"""Affine group-quantized K/V row cache (2 / 3 / 4 / 8 bit) for the generic round-driver layer.

The user options ``YUNSHU_KV_QUANT_BITS=auto|2|3|4`` (and per-model ``kv_cache_quant_bits``) on a text model.
Same quantizer as mlx-lm's ``QuantizedKVCache`` (``mx.quantize``, affine, group size 64), one shared mechanism for
every width. A row's bf16 prefill cache is quantized once when it joins the decode batch (:meth:`QuantRowCache.from_kv`),
new K/V are quantized on write, and ``update_and_fetch`` hands the model the dequantized K/V of everything stored, so
the model's own attention runs unchanged (memory is saved; the step still reads the dequantized keys, like
``DequantKVCache``). The attribute is ``kv_bits``, not ``bits``: mlx-lm's attention dispatches on ``cache.bits`` to a
quantized attention that expects the raw tuples.

Lossy by construction: a row on this cache must never be stored into the lossless prefix-cache namespace.
"""

from __future__ import annotations

import mlx.core as mx
from mlx_vlm.models.cache import KVCache

GROUP_SIZE = 64
BITS = (2, 3, 4, 8)
# auto: quantize (8-bit) a row once its KV would reach this size (the old text engine's gate)
AUTO_GATE_BYTES = 2 * 1024**3


def group_ok(head_dim: int) -> bool:
    return head_dim > 0 and head_dim % GROUP_SIZE == 0


def _pad(a: mx.array, n: int) -> mx.array:
    if n <= 0:
        return a
    return mx.concatenate(
        [a, mx.zeros((*a.shape[:2], n, a.shape[3]), dtype=a.dtype)], axis=2
    )


class QuantRowCache(KVCache):
    """Single-row KV cache stored as affine-quantized codes (see the module docstring)."""

    offset: int
    keys: mx.array | None

    def __init__(self, bits: int = 8) -> None:
        super().__init__()
        if bits not in BITS:
            raise ValueError(f"QuantRowCache: unsupported KV bits {bits}")
        self.kv_bits = bits
        self.k_scales: mx.array | None = None
        self.v_scales: mx.array | None = None
        self.k_biases: mx.array | None = None
        self.v_biases: mx.array | None = None

    @classmethod
    def from_kv(cls, cache: KVCache, bits: int) -> QuantRowCache:
        """Quantize a bf16 ``KVCache`` (its first ``offset`` keys) once."""
        out = cls(bits)
        n = int(cache.offset)
        if cache.keys is not None and n:
            out.update_and_fetch(cache.keys[..., :n, :], cache.values[..., :n, :])
        out.offset = n
        return out

    def _buffers(self) -> tuple:
        return (
            self.keys,
            self.values,
            self.k_scales,
            self.v_scales,
            self.k_biases,
            self.v_biases,
        )

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        prev, t = self.offset, int(keys.shape[2])
        end = prev + t
        kq = mx.quantize(keys, group_size=GROUP_SIZE, bits=self.kv_bits)
        vq = mx.quantize(values, group_size=GROUP_SIZE, bits=self.kv_bits)
        new = (kq[0], vq[0], kq[1], vq[1], kq[2], vq[2])
        if self.keys is None:
            cap = -(-end // max(int(self.step), 64)) * max(int(self.step), 64)
            bufs = [mx.zeros((*a.shape[:2], cap, a.shape[3]), a.dtype) for a in new]
        else:
            bufs = list(self._buffers())
            cap = int(bufs[0].shape[2])
            if end > cap:
                step = max(int(self.step), 64)
                grow = -(-end // step) * step - cap
                bufs = [_pad(b, grow) for b in bufs]
        for b, a in zip(bufs, new, strict=True):
            b[..., prev:end, :] = a
        (
            self.keys,
            self.values,
            self.k_scales,
            self.v_scales,
            self.k_biases,
            self.v_biases,
        ) = bufs
        self.offset = end
        return self.dequantized(end)

    def dequantized(self, n: int | None = None) -> tuple[mx.array, mx.array]:
        end = self.offset if n is None else int(n)
        assert self.keys is not None and self.values is not None
        assert self.k_scales is not None and self.v_scales is not None
        assert self.k_biases is not None and self.v_biases is not None

        def deq(w, s, b):
            return mx.dequantize(
                w[..., :end, :],
                s[..., :end, :],
                b[..., :end, :],
                group_size=GROUP_SIZE,
                bits=self.kv_bits,
            )

        return (
            deq(self.keys, self.k_scales, self.k_biases),
            deq(self.values, self.v_scales, self.v_biases),
        )

    @property
    def state(self):
        if self.keys is None:
            return (None,) * 6
        n = self.offset
        return tuple(b[..., :n, :] for b in self._buffers())

    @state.setter
    def state(self, v):
        (
            self.keys,
            self.values,
            self.k_scales,
            self.v_scales,
            self.k_biases,
            self.v_biases,
        ) = v
        self.offset = 0 if self.keys is None else int(self.keys.shape[2])

    @property
    def nbytes(self) -> int:
        return 0 if self.keys is None else sum(int(a.nbytes) for a in self._buffers())


def kv_bytes_per_token(cache: list) -> int:
    """bf16 K+V bytes per token over the plain full-attention layers of a row's cache (what quantizing saves)."""
    total = 0
    for c in cache:
        if type(c) is KVCache and c.keys is not None:
            _b, h, _t, d = c.keys.shape
            total += 2 * int(h) * int(d) * c.keys.dtype.size
    return total


def row_bits(kv_format: str, cache: list, tokens: int) -> int | None:
    """KV bits for a row joining the decode batch: ``qN`` always N; ``auto`` 8 once ``tokens`` (prompt + the reply
    cap) of KV reaches ``AUTO_GATE_BYTES``; None keeps the row bf16 (also for a head size the group does not divide)."""
    if kv_format[:1] == "q" and kv_format[1:].isdigit():
        bits: int | None = int(kv_format[1:])
    elif kv_format == "auto":
        bits = 8 if kv_bytes_per_token(cache) * tokens >= AUTO_GATE_BYTES else None
    else:
        return None
    if bits is None:
        return None
    heads = [
        c.keys.shape[3] for c in cache if type(c) is KVCache and c.keys is not None
    ]
    return bits if heads and all(group_ok(int(d)) for d in heads) else None
