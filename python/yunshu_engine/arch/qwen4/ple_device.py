# Patches upstream (MIT): mlx-vlm qwen4_exp ShardedEmbedding.__call__ looks rows up without a host sync
# (tracked in vendor.json; Blaizzy/mlx-vlm).
"""Device-side lookup of the qwen4_exp resident n-gram (PLE) table.

Upstream's ``ShardedEmbedding.__call__`` reads the looked-up ids on the host (``mx.eval(flat)``, then ``tolist()``)
to touch only the shards the ids fall in, out of 128. That evaluation sits inside the layer loop: a speculative
window whose draft tokens are still a lazy device chain stops the host's graph build at the PLE layer until the
chain ends, so the GPU idles while the host builds the other layers (an MTP round: 1.5 to 2.8 ms of GPU idle
before the verify, about 80% of the round's idle; the plain pipelined step pays it too).

The shards of one table are rows of one logical table (a global id = shard offset + local id), so the
checkpoint's shard tensors are concatenated once at load into one quantized table and a lookup is one device
gather plus the dequantize of the gathered rows: the same rows and the same arithmetic as upstream's per-shard
lookups (``QuantizedEmbedding``: dequantize(weight[x], scales[x], biases[x])), with upstream's
``zeros.at[positions].add(values)`` kept as ``+ 0`` so even the sign of a zero row is the same. Nothing is
evaluated on the host. Tables the stack cannot take (unquantized shards, mixed formats) keep upstream's lookup
and are counted (fallback ``ple_device``). The SSD-resident table (``ple_storage``, the Flash-Next preview's) is
another class and keeps its own reads.
"""

from __future__ import annotations

from typing import Any

from yunshu_engine import engagement, fallbacks
from yunshu_engine.kernels import install_registry
from yunshu_engine.kernels.patching import PatchSet

_PATCHES = PatchSet()
_STATE: dict[str, Any] = {"installed": False}


def _quant_format(shards: list) -> tuple[int, int, str] | None:
    """The one (bits, group size, mode) of quantized shards, or None when they cannot be stacked."""
    if not shards:
        return None
    if not all(hasattr(s, "scales") and hasattr(s, "bits") for s in shards):
        return None
    found = {
        (int(s.bits), int(s.group_size), str(getattr(s, "mode", "affine")))
        for s in shards
    }
    return found.pop() if len(found) == 1 else None


GROUPS = 4  # stacked tables a PLE table is built as: the load peak is one group (a quarter of the table), a lookup masks over the groups


def stack(table: Any, groups: int = GROUPS) -> bool:
    """Concatenate ``table.shards`` into ``groups`` quantized tables of consecutive shards (true), or leave the table on upstream's lookup (false).

    Each group is built from its own shards and those are dropped before the next group, so the load peak is one group above
    the table's own size, not a second copy of the table."""
    import mlx.core as mx

    if getattr(table, "_yunshu_device", None) is not None:
        return True
    shards = list(getattr(table, "shards", None) or [])
    fmt = _quant_format(shards)
    if fmt is None or any(getattr(s, "biases", None) is None for s in shards):
        fallbacks.record(
            "ple_device",
            "PLE shards are not one quantized affine format: upstream's host lookup",
        )
        return False
    groups = max(1, min(int(groups), len(shards)))
    per = -(-len(shards) // groups)
    weights, scales, biases, starts, rows = [], [], [], [], []
    at = 0
    for lo in range(0, len(shards), per):
        part = shards[lo : lo + per]
        w = mx.concatenate([s.weight for s in part], axis=0)
        sc = mx.concatenate([s.scales for s in part], axis=0)
        bi = mx.concatenate([s.biases for s in part], axis=0)
        mx.eval(w, sc, bi)
        empty = mx.zeros((0,), dtype=mx.uint32)
        for s in part:
            s.weight, s.scales, s.biases = (
                empty,
                empty,
                empty,
            )  # the source rows are free from here
        mx.clear_cache()
        weights.append(w)
        scales.append(sc)
        biases.append(bi)
        starts.append(at)
        rows.append(int(w.shape[0]))
        at += rows[-1]
    table.stacked_weight, table.stacked_scales, table.stacked_biases = (
        weights,
        scales,
        biases,
    )
    table.shards = []  # the stacked tables hold the rows now
    table._yunshu_device = (*fmt, tuple(starts), tuple(rows))
    return True


def lookup(table: Any, indices: Any) -> Any:
    """The rows ``indices`` (any shape) of a stacked table: [*indices.shape, dims], bf16 as upstream's."""
    import mlx.core as mx

    bits, group, mode, starts, rows = table._yunshu_device
    flat = indices.reshape(-1)
    out = None
    for w, sc, bi, start, n in zip(
        table.stacked_weight,
        table.stacked_scales,
        table.stacked_biases,
        starts,
        rows,
        strict=True,
    ):
        local = flat - start
        inside = (local >= 0) & (local < n)
        pick = mx.where(inside, local, 0)
        part = mx.dequantize(
            w[pick],
            scales=sc[pick],
            biases=bi[pick],
            group_size=group,
            bits=bits,
            mode=mode,
        )
        part = mx.where(inside[:, None], part, mx.zeros((), part.dtype))
        out = part if out is None else out + part
    assert out is not None  # the table has at least one group
    out = out + mx.zeros(
        (), out.dtype
    )  # upstream adds each row into zeros: -0.0 becomes +0.0
    engagement.count("ple_device_lookup")
    return out.reshape(*indices.shape, table.dims)


def install() -> bool:
    """Route stacked tables' lookups through ``lookup`` (idempotent); tables never stacked keep upstream's."""
    try:
        from yunshu_engine.arch.qwen4.family import qwen4_first_module

        language = qwen4_first_module("language")
    except Exception:  # noqa: BLE001 - mlx_vlm without a Qwen4 module
        return False
    if language is None or _STATE["installed"]:
        return bool(_STATE["installed"])
    cls = language.ShardedEmbedding
    original = cls.__call__

    def __call__(self, indices):
        if getattr(self, "_yunshu_device", None) is not None:
            return lookup(self, indices)
        return original(self, indices)

    _PATCHES.setattr(cls, "__call__", __call__)
    install_registry.touched("arch.qwen4.ple_device")
    _STATE["installed"] = True
    return True


def stack_model(language_model: Any) -> int:
    """Stack every resident PLE table of a loaded Qwen4 language model. Returns how many tables run on the device."""
    language = None
    try:
        from yunshu_engine.arch.qwen4.family import qwen4_first_module

        language = qwen4_first_module("language")
    except Exception:  # noqa: BLE001
        return 0
    if language is None:
        return 0
    stacked = 0
    for _name, module in language_model.named_modules():
        if isinstance(module, language.ShardedEmbedding) and stack(module):
            stacked += 1
    if stacked:
        install()
    return stacked


def uninstall() -> None:
    _PATCHES.restore()
    _STATE["installed"] = False


install_registry.register("arch.qwen4.ple_device", uninstall, patches=_PATCHES)
