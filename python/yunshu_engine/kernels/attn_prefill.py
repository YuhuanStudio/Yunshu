# Upstream (derived): ml-explore/mlx (MIT), steel_attention_nax.h @ v0.32.3
# Patches upstream mlx-vlm symbols (see vendor.json kind=patches; `just vendor-check` flags source changes)
"""Prefill attention of the Qwen3.5-family full-attention layers (D=256, GQA) with a smaller query tile.

MLX 0.32.3 runs head-dim-256 prefill attention through ``attention_nax_dsplit`` with BQ=64 (8
simdgroups). This module compiles the very same installed kernel body for BQ=32 (4 simdgroups: more
resident threadgroups per core) and replaces its score-exchange layout (per-lane-linear, 16-way bank
conflicts) with a lane-minor one. Per-row arithmetic is untouched: same BK=32 key blocks in the same
order, same D-split reduction ``slot0 + slot1``, same online softmax and normalisation. Output is
bit-identical to ``mx.fast.scaled_dot_product_attention`` (checked by tests/unit and the GPU identity
probe scripts/research/prefillspeed_attn_identity.py); only the schedule changes.

Engaged only for: MLX 0.32.3, M5-generation GPU, bf16, batch 1, causal mask, no sinks, a plain (not
quantized) KV cache, 24/4 heads of D=256 (any GQA factor), and at least ``MIN_ROWS`` query rows on the legacy path. Qualified split-invariant 27B
prompt scopes use BQ32 at every positive query length, including unaligned tails; their arithmetic
is explicitly named in APC keys. Tails of at most 16 rows use BQ16 with one query simdgroup, preserving the
BK32 and D-split arithmetic (canonical64/split component identity on both dense
and Flash-Next head geometries). Short-piece outputs can differ from old stock MLX. Decode and
speculative verify keep their original dispatch. Everything else calls the stock function.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import logging
import re
from functools import cache
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from yunshu_engine.kernels import install_registry

from . import gdn_prefill, scope, select
from .patching import PatchSet

_PATCHES = PatchSet()

logger = logging.getLogger(__name__)

BQ, BK, BD, WM, WN = 32, 32, 256, 2, 2
MIN_ROWS = 1024
_SCALE = BD**-0.5
_STATE: dict[str, Any] = {
    "installed": False,
    "enabled": False,
    "dispatches": 0,
    "stock": 0,
    "stock_fn": None,  # the module's own function, kept by _install
    "why": {},
}


@cache
def header(align_q: bool, align_k: bool) -> str:
    """The installed MLX D-split attention, as a callable function with fixed function constants."""
    root = Path(str(importlib.metadata.distribution("mlx").locate_file("mlx/include")))
    seen = {"mlx/backend/metal/kernels/utils.h"}  # mx.fast.metal_kernel prepends utils

    def expand(name: str) -> str:
        if name in seen:
            return ""
        seen.add(name)
        text = (root / name).read_text()
        return re.sub(
            r'^\s*#include "([^"]+)"', lambda m: expand(m[1]), text, flags=re.M
        ).replace("#pragma once", "")

    path = "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"
    text = (root / path).read_text()
    prefix = text[: text.index("// clang-format off")]
    at = text.index("void attention_nax_dsplit(")
    begin = text.rfind("template <", 0, at)
    body = text[begin:]
    opening = body.index("{ // clang-format on")
    signature, impl = body[:opening], body[opening:]
    signature = re.sub(r"\[\[.*?\]\]", "", signature, flags=re.S)
    signature = signature.replace(
        " void attention_nax_dsplit(", " METAL_FUNC void yunshu_attn_dsplit("
    )
    signature = signature.replace("const constant Attn", "const thread Attn")
    signature = signature.replace(
        "uint3 lid )", "uint3 lid, threadgroup AccumType (&s_xchg)[WM][WN][BK * 16])"
    )
    declaration = "threadgroup AccumType s_xchg[WM][WN][TK * kEPF * 32];"
    if declaration not in impl or "(&s_xchg)" not in signature:
        raise ValueError("native D-split scratch signature changed")
    impl = impl.replace(
        declaration, 'static_assert(TK * kEPF * 32 == BK * 16, "scratch shape");'
    )
    old = "base + ik * kEPF + i]"
    if impl.count(old) != 3:
        raise ValueError("native exchange indexing changed")
    impl = impl.replace(old, "(ik * kEPF + i) * 32 + short(simd_lane_id)]")
    values = {
        "align_Q": align_q,
        "align_K": align_k,
        "has_mask": False,
        "do_causal": True,
        "has_sinks": False,
        "save_lse": False,
    }
    prefix = re.sub(
        r"constant bool (\w+) \[\[function_constant\(\d+\)\]\];",
        lambda m: f"constant bool {m[1]} = {'true' if values[m[1]] else 'false'};",
        prefix,
    )
    # MLX main's sliding-window support: no window (0), so has_window folds to false
    prefix = re.sub(
        r"constant int window_size \[\[function_constant\(\d+\)\]\];",
        "constant int window_size = 0;",
        prefix,
    )
    prefix = re.sub(
        r'^\s*#include "([^"]+)"', lambda m: expand(m[1]), prefix, flags=re.M
    )
    check_constants_fixed(prefix)
    return prefix + signature + impl


def check_constants_fixed(prefix: str) -> None:
    """A function constant left unspecialized aborts the process when the pipeline is built (Metal validation), so
    a new upstream constant must refuse the header here, where ``enable`` falls back to stock, not at the first prefill."""
    left = re.findall(r"constant \w+ \w+ \[\[function_constant\(\d+\)\]\]", prefix)
    if left:
        raise ValueError(
            f"unspecialized function constants in the installed MLX: {left}"
        )


@cache
def kernel(
    align_q: bool, align_k: bool, heads: int, kv_heads: int, short: bool = False
) -> Any:
    bq, wm = (16, 1) if short else (BQ, WM)
    h = header(align_q, align_k)
    lse_arg = "nullptr, " if "device float* LSE" in h else ""
    source = f"""
    threadgroup float s_xchg[{wm}][{WN}][{BK} * 16];
    AttnParams params;
    params.B = 1; params.H = {heads}; params.D = {BD};
    params.qL = Q_shape[2]; params.kL = K_shape[2]; params.gqa_factor = {heads // kv_heads};
    params.scale = {_SCALE}f;
    params.NQ = (params.qL + {bq} - 1) / {bq};
    params.NK = (params.kL + {BK} - 1) / {BK};
    params.NQ_aligned = params.qL / {bq}; params.NK_aligned = params.kL / {BK};
    params.qL_rem = params.qL % {bq}; params.kL_rem = params.kL % {BK};
    params.qL_off = params.kL - params.qL;
    for (int i = 0; i < 3; i++) {{
      params.Q_strides[i] = Q_strides[i];
      params.K_strides[i] = K_strides[i];
      params.V_strides[i] = V_strides[i];
    }}
    params.O_strides[0] = {heads} * params.qL * {BD};
    params.O_strides[1] = params.qL * {BD}; params.O_strides[2] = {BD};
    yunshu_attn_dsplit<bfloat, {bq}, {BK}, {BD}, {wm}, {WN}, float, float>(Q, K, V, O, &params,
      nullptr, nullptr, nullptr, {lse_arg}thread_index_in_simdgroup,
      simdgroup_index_in_threadgroup, threadgroup_position_in_grid,
      thread_position_in_threadgroup, s_xchg);
    """
    name = (
        "yunshu_attn_prefill_" + hashlib.sha256((h + source).encode()).hexdigest()[:16]
    )
    if short:
        logger.info(
            "Prefill attention short BQ16 compiled: heads=%d/%d", heads, kv_heads
        )
    return mx.fast.metal_kernel(
        name=name,
        input_names=["Q", "K", "V"],
        output_names=["O"],
        header=h,
        source=source,
        ensure_row_contiguous=False,
    )


def eligible(
    q_shape: tuple[int, ...],
    k_shape: tuple[int, ...],
    dtype: Any,
    scale: float,
    split: bool = False,
) -> bool:
    """Pure shape/dtype test; the caller has already checked mask/sinks/cache kind. ``split``: the call is a split-invariant
    prompt segment (the entry reads ``gdn_prefill.split_math()`` once and passes it down): even one query row takes the kernel."""
    return select.accepts(
        "attn.prefill", "tile", (q_shape, k_shape), dtype, scale, split=split
    )


def _rule(
    shape: tuple, dtype: Any, quant: Any, device: frozenset, *, split: bool = False
) -> str | None:
    q_shape, k_shape = shape
    if len(q_shape) != 4 or len(k_shape) != 4:
        return "rank"
    b, h, rows, d = q_shape
    bk, hk, keys, dk = k_shape
    if b != 1 or bk != 1:
        return "batch"
    if d != BD or dk != BD:
        return "head-dim"
    if hk <= 0 or h % hk:
        return "heads"
    if rows < (1 if split else MIN_ROWS):
        return "rows"
    if keys < rows:
        return "keys"
    if dtype != mx.bfloat16:
        return "dtype"
    if abs(quant - _SCALE) >= 1e-12:
        return "scale"
    return None


select.register("attn.prefill", "tile", _rule)


_COUNTED_SKIPS = ("shape", "kv-dtype-shape")


def _note_skip(why: str, queries, keys, values) -> None:
    from .. import fallbacks

    fallbacks.record(
        f"attn_prefill_{why.replace('-', '_')}",
        lambda: (
            f"queries={tuple(queries.shape)} keys={tuple(keys.shape)} values={tuple(values.shape)} "
            f"dtype={queries.dtype} keys_dtype={keys.dtype}: stock SDPA"
        ),
    )


def skip_reason(
    queries, keys, values, cache, scale, mask, sinks, split: bool = False
) -> str | None:
    """Why a call keeps the stock function (None: the replacement takes it). ``split``: see ``eligible``."""
    if sinks is not None:
        return "sinks"
    singleton_prefill = split and queries.shape[-2] == 1 and mask is None
    if not singleton_prefill and not (isinstance(mask, str) and mask == "causal"):
        return f"mask:{type(mask).__name__}"
    if type(cache).__name__ not in ("KVCache", "BatchKVCache"):
        return f"cache:{type(cache).__name__}"
    if hasattr(cache, "bits"):
        return "quantized-cache"
    if keys.dtype != mx.bfloat16 or values.shape != keys.shape:
        return "kv-dtype-shape"
    if not eligible(
        tuple(queries.shape), tuple(keys.shape), queries.dtype, scale, split
    ):
        return "shape"
    return None


def stats() -> dict[str, Any]:
    return {
        "dispatches": _STATE["dispatches"],
        "stock": _STATE["stock"],
        "long_skips": dict(_STATE["why"]),
    }


def attend(q: mx.array, k: mx.array, v: mx.array, tail: bool = False) -> mx.array:
    """``tail``: the short prompt tail after the last aligned boundary (the entry reads ``gdn_prefill.in_tail()`` once)."""
    _, h, rows, _ = q.shape
    _, hk, keys, _ = k.shape
    # A short restored tail has no work for the second query simdgroup.
    # Keep BK32 and the two D partials in their canonical reduction order.
    short = tail and 1 <= rows <= 16
    bq, wm = (16, 1) if short else (BQ, WM)
    fn = kernel(rows % bq == 0, keys % BK == 0, h, hk, short)
    _STATE["dispatches"] += 1
    if _STATE["dispatches"] == 1:
        logger.info(
            "Prefill attention BQ%d engaged: rows=%d keys=%d heads=%d/%d",
            bq,
            rows,
            keys,
            h,
            hk,
        )
    out = fn(
        inputs=[q, k, v],
        grid=((rows + bq - 1) // bq * 32, h * wm * WN, 1),
        threadgroup=(32, wm * WN, 1),
        output_shapes=[q.shape],
        output_dtypes=[mx.bfloat16],
    )
    return cast(mx.array, out[0])


def supported_device() -> bool:
    from .nax_prefill import m5_class, mlx_supported

    return mlx_supported() and m5_class()


def arithmetic_id() -> str:
    """Identifies the attention arithmetic. Output equals stock MLX, so this is informational only."""
    return (
        "attn-bq32-swz-" + hashlib.sha256(header(True, True).encode()).hexdigest()[:12]
    )


def enabled() -> bool:
    return bool(_STATE["enabled"])


def _set_enabled(value: bool) -> None:
    _STATE["enabled"] = bool(value)


scope.bind("attn_enabled", enabled, _set_enabled, False)


def dispatches() -> int:
    return int(_STATE["dispatches"])


def enable(model=None) -> bool:
    """Turn the replacement on for the measured MLX/device pair and patch the mlx-vlm call (idempotent)."""
    if scope.put("attn_enabled", False):
        _STATE["enabled"] = False
    _STATE["dispatches"] = 0
    if not supported_device():
        return False
    try:
        header(True, True)
        header(False, False)
    except (OSError, ValueError, RuntimeError) as exc:
        from yunshu_engine import fallbacks

        # counted and logged: the verify gates read fallbacks as an engagement failure
        fallbacks.record("attn_prefill_header", f"installed MLX header refused: {exc}")
        return False
    _install(model)
    if scope.put("attn_enabled", True):
        _STATE["enabled"] = True
    return True


def disable() -> None:
    if scope.put("attn_enabled", False):
        _STATE["enabled"] = False


def sdpa(
    queries,
    keys,
    values,
    cache,
    scale,
    mask,
    sinks=None,
    *,
    split: bool,
    tail: bool | None = None,
):
    """The one attention decision of a Qwen3.5 call: the BQ32 kernel when ``skip_reason`` allows it, else the stock
    function. ``split`` / ``tail`` are the call's plan bits. The patched module function below reads them from the
    scope (``tail=None``: read when the kernel takes the call); an owned attention block (``arch/qwen35/attn_split``)
    passes the bits it read once at its entry."""
    if _STATE["enabled"]:
        why = skip_reason(queries, keys, values, cache, scale, mask, sinks, split)
        if why is None:
            return attend(
                queries,
                keys,
                values,
                gdn_prefill.in_tail() if tail is None else tail,
            )
        if queries.shape[-2] >= MIN_ROWS:
            _STATE["why"][why] = _STATE["why"].get(why, 0) + 1
            # designed skips (sinks, masks, cache kinds) are not counted
            if why in _COUNTED_SKIPS:
                _note_skip(why, queries, keys, values)
    _STATE["stock"] += 1
    return _STATE["stock_fn"](queries, keys, values, cache, scale, mask, sinks)


def _install(model=None) -> None:
    from mlx_vlm.models.qwen3_5 import language as lang

    _STATE["stock_fn"] = lang.scaled_dot_product_attention

    def scaled_dot_product_attention(
        queries, keys, values, cache, scale, mask, sinks=None
    ):
        # the one read of the plan's split bit for this call (an owned block passes the bits it read at its entry)
        return sdpa(
            queries,
            keys,
            values,
            cache,
            scale,
            mask,
            sinks,
            split=gdn_prefill.split_math() if _STATE["enabled"] else False,
        )

    if model is not None:
        from ..blocks.owned import bind_globals

        for _, module in model.named_modules():
            bind_globals(
                module, {"scaled_dot_product_attention": scaled_dot_product_attention}
            )
    _STATE["sdpa"] = scaled_dot_product_attention
    _STATE["installed"] = True


def uninstall() -> None:
    """Put back the Qwen3.5 module's own attention function (and the model class of the attention modules a block owns)."""
    from ..blocks import owned

    owned.release("kernels.attn_prefill")
    _PATCHES.restore()
    _STATE["installed"] = False


install_registry.register("kernels.attn_prefill", uninstall, patches=_PATCHES)
