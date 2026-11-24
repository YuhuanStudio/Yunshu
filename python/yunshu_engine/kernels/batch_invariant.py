# Upstream (inspired): incoai/splash (Apache-2.0) runtime/metal/kernels/common/paged_attention_tile.h @ c64a578f
# Patches upstream mlx, mlx-vlm symbols (see vendor.json kind=patches; `just vendor-check` flags source changes)
"""Batch-invariant decode for Qwen3.5-family targets (Splash-style lossless spec).

Every target matmul for decode (1 row) and speculative verify (2-8 rows) goes
through one kernel whose per-row result does not depend on how many rows share
the call: oMLX's ``sg8`` simdgroup-matrix quantized matmul, fed at least 4 rows
(zero-padded; measured row-invariant for 4..8 rows and for a padded single row,
2026-09-28 sg8 invariance sweep). Layers ``sg8`` does
not cover (tiny GDN ``in_proj_a/b``) use mlx-vlm's exact verify path, whose rows
already equal single-row decode. GatedDeltaNet and attention verify paths are the
bit-exact ones from ``kernels.omlx``.

Result: greedy output with speculative decoding on is token-identical to the
same engine with it off (the guarantee Splash calls lossless). It is *not*
bit-identical to stock MLX single-row GEMV decode; that drift is expected and
measured separately.

Only modules marked by :func:`mark_target` are rerouted, so a draft model keeps
its stock kernels. Prefill chunks (> 8 rows) keep stock kernels in both modes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine.kernels import install_registry

from . import scope
from .patching import PatchSet

_PATCHES = PatchSet()

logger = logging.getLogger(__name__)

MAX_ROWS = 8
MIN_ROWS = 4
_STATE: dict = {"installed": False, "active": True, "providers": None}


@dataclass(frozen=True)
class Providers:
    """The family's verify kernels this module routes through (the caller names its family; nothing here imports
    an arch package): ``qmm`` the verify-qmm module (``sg8_eligible``, ``vk_qmm_sg8``, ``_add_rms_eligible``,
    ``add_rms_norm``), ``pack_projections`` the NAX repack entry, ``packed_linear`` the module holding ``PackedLinear``,
    ``serial_scope`` a context manager that arms the family's one-row (row-exact) verify arithmetic and restores the
    previous arming on exit (None: the family has no separate one-row arming)."""

    qmm: Any
    pack_projections: Callable[..., int]
    packed_linear: Any
    serial_scope: Callable[[], AbstractContextManager[None]] | None = None


def set_active(active: bool) -> None:
    """Route the next forward passes through the invariant kernels or not.

    Invariance only matters for greedy requests (spec on must equal spec off);
    sampled requests never draft, so they take the faster stock kernels. Set
    per request on the single MLX thread, before its graphs are built.
    """
    if not scope.set_flag("bi_active", bool(active)):
        _STATE["active"] = bool(active)


def _set_active(value: bool) -> None:
    _STATE["active"] = bool(value)


scope.bind("bi_active", lambda: _STATE["active"], _set_active, True)


def scaled_linear_types() -> tuple:
    """mlx-vlm's ``ScaledQuantizedLinear`` (NVFP4 wrapper with a global scale) if the installed
    version has it; mlx-vlm 63fc979 admits it to the verify-linear gate (all-singleton rows)."""
    try:
        from mlx_vlm.quantization.nvfp4 import ScaledQuantizedLinear
    except ImportError:
        return ()
    return (ScaledQuantizedLinear,)


def scaled_rows(linear: Any, x: mx.array) -> mx.array | None:
    """Rows of a scaled NVFP4 projection, each through the single-token call decode makes
    (mlx-vlm ``_target_verify_singletons``: its FP32 projection and global scale round once per
    row). None when ``linear`` is not one or the call is a single row."""
    types = scaled_linear_types()
    if (
        not types
        or not isinstance(linear, types)
        or x.ndim != 3
        or x.shape[0] * x.shape[1] == 1
    ):
        return None
    return mx.concatenate(
        [
            mx.concatenate(
                [linear(x[b : b + 1, t : t + 1]) for t in range(x.shape[1])], axis=1
            )
            for b in range(x.shape[0])
        ],
        axis=0,
    )


def is_installed() -> bool:
    return bool(_STATE["installed"])


def mark_target(language_model: Any) -> int:
    """Flag every QuantizedLinear of the target language model; return count."""
    n = 0
    for _, module in language_model.named_modules():
        if isinstance(module, nn.QuantizedLinear):
            module._yunshu_invariant = True
            n += 1
    return n


def _sg8():
    return _STATE["providers"].qmm


def invariant_linear(linear: Any, x: mx.array, exact_fallback) -> mx.array:
    """Row-invariant projection for a marked target layer, else ``exact_fallback``."""
    if (
        _STATE["active"]
        and getattr(linear, "_yunshu_invariant", False)
        and isinstance(linear, nn.QuantizedLinear)
        and x.ndim == 3
        and getattr(linear, "mode", "affine") == "affine"
    ):
        batch, length, k = x.shape
        rows = batch * length
        n = linear.scales.shape[0]
        q = _sg8()
        if rows <= MAX_ROWS and q.sg8_eligible(
            max(rows, MIN_ROWS), k, n, linear.bits, linear.group_size, x.dtype
        ):
            x2 = x.reshape(rows, k)
            if rows < MIN_ROWS:
                x2 = mx.concatenate([x2, mx.zeros((MIN_ROWS - rows, k), dtype=x.dtype)])
            y = q.vk_qmm_sg8(
                x2,
                linear.weight,
                linear.scales,
                linear.biases,
                group_size=linear.group_size,
                bits=linear.bits,
            )[:rows]
            if "bias" in linear:
                y = y + linear["bias"]
            return y.reshape(batch, length, n)
        # one-row decode and wider prefill are the exact path by design
        if 1 < rows <= MAX_ROWS:
            _note_miss(rows, k, n, linear.bits, linear.group_size)
    return exact_fallback(linear, x)


def _note_miss(rows: int, k: int, n: int, bits: int, group_size: int) -> None:
    """Counted: a verify-shaped marked projection the row-invariant sg8 kernel does not take."""
    from .. import fallbacks

    fallbacks.record(
        "batch_invariant_sg8",
        lambda: (
            f"rows={rows} K={k} N={n} bits={bits} group={group_size}: exact (non-invariant) qmm"
        ),
    )


_ZERO_ROWS: dict = {}


def _zero_row(x: mx.array) -> mx.array:
    """A cached all-zero row shaped like ``x`` (one launch fewer than
    ``zeros_like`` per padded projection)."""
    key = (tuple(x.shape), x.dtype)
    z = _ZERO_ROWS.get(key)
    if z is None:
        z = _ZERO_ROWS[key] = mx.zeros(x.shape, dtype=x.dtype)
        mx.eval(z)
    return z


def _install_packed(model: Any, providers: Providers, mtp_engaged: bool = False) -> int:
    """Repack eligible 4-bit target projections for the M5 tensor unit and pad
    single-row calls to 2 rows: the packed tensor-unit kernel is row-invariant
    for 2..8 rows (docs/.../nax-packed-invariance.jsonl) but 1 row takes a
    different matvec kernel."""
    packed = providers.pack_projections(model, mtp_engaged=mtp_engaged)
    cls = providers.packed_linear.PackedLinear
    if packed and not getattr(cls, "_yunshu_invariant_pad", False):
        orig = cls.__call__

        def call(self, x):
            if _STATE["active"] and x.ndim == 3 and x.shape[0] * x.shape[1] == 1:
                pad = mx.concatenate([x, _zero_row(x)], axis=1)
                return orig(self, pad)[:, :1]
            return orig(self, x)

        _PATCHES.setattr(cls, "__call__", call)
        _PATCHES.setattr(cls, "_yunshu_invariant_pad", True)
    return packed


def install(
    language_model: Any,
    model: Any = None,
    packed: bool = False,
    mtp_engaged: bool = False,
    *,
    providers: Providers,
) -> dict:
    """Route the target's decode + verify matmuls through invariant kernels.

    ``packed`` (needs the full ``model``) moves eligible 4-bit projections to
    oMLX's NAX packed kernel; remaining quantized projections use sg8.
    ``mtp_engaged`` admits MoE checkpoints to the packed path (their stock forward is slower).
    """
    _STATE["providers"] = providers
    n_packed = (
        _install_packed(model, providers, mtp_engaged=mtp_engaged)
        if packed and model is not None
        else 0
    )
    import mlx_vlm.speculative.ops.linear as ops
    from mlx_vlm.models import quantized_verifier as qv
    from mlx_vlm.models.qwen3_5 import language as q35
    from mlx_vlm.models.qwen3_5 import speculative_verifier as sv

    marked = mark_target(language_model)
    if not _STATE["installed"]:
        stock_call = nn.QuantizedLinear.__call__

        def exact_rows(linear, x):
            # Layers sg8 cannot take: every row must equal stock single-row
            # decode. Never re-enter the patched ops functions from here.
            if isinstance(linear, nn.Linear) and x.ndim == 3 and x.shape[1] > 1:
                # BF16 checkpoints and floating-point GDN gates also need the
                # decode GEMV reduction. A verify GEMM is not row-invariant.
                return mx.concatenate(
                    [linear(x[:, t : t + 1]) for t in range(x.shape[1])], axis=1
                )
            scaled = scaled_rows(linear, x)
            if scaled is not None:
                return scaled
            if not isinstance(linear, nn.QuantizedLinear):
                return linear(x)
            if x.ndim != 3 or x.shape[0] * x.shape[1] == 1:
                return stock_call(linear, x)
            out = qv.optimized_affine_linear(linear, x)
            if out is not None:
                return out
            rows = [
                stock_call(linear, x[b : b + 1, t : t + 1])
                for b in range(x.shape[0])
                for t in range(x.shape[1])
            ]
            return mx.concatenate(rows, axis=0).reshape(*x.shape[:2], -1)

        # Inactive (sampled or multi-row batches): the verify kernels that
        # were installed before us, not the slow exact per-row fallback.
        orig_linear = ops._target_verify_linear
        orig_linears = ops._target_verify_linears
        orig_quantized = ops._target_verify_quantized_linear

        def inv_linear(linear, x):
            if not _STATE["active"]:
                return orig_linear(linear, x)
            return invariant_linear(linear, x, exact_rows)

        def inv_linears(linears, x):
            if not _STATE["active"]:
                return orig_linears(linears, x)
            return tuple(inv_linear(linear, x) for linear in linears)

        def inv_quantized(linear, x):
            if not _STATE["active"]:
                return orig_quantized(linear, x)
            return inv_linear(linear, x)

        _PATCHES.setattr(ops, "_target_verify_linear", inv_linear)
        _PATCHES.setattr(ops, "_target_verify_linears", inv_linears)
        _PATCHES.setattr(ops, "_target_verify_quantized_linear", inv_quantized)
        for mod in (sv, q35):
            for name, fn in (
                ("_target_verify_linear", inv_linear),
                ("_target_verify_linears", inv_linears),
                ("_target_verify_quantized_linear", inv_quantized),
            ):
                if hasattr(mod, name):
                    _PATCHES.setattr(mod, name, fn)

        def call(self, x):
            if (
                _STATE["active"]
                and getattr(self, "_yunshu_invariant", False)
                and x.ndim == 3
            ):
                if x.shape[0] * x.shape[1] <= MAX_ROWS:
                    return invariant_linear(self, x, exact_rows)
                if x.shape[1] == 1:
                    # More decode rows than sg8 takes: the same kernel per 8-row
                    # piece, so a row's arithmetic never depends on how many share it.
                    return mx.concatenate(
                        [
                            invariant_linear(self, x[b : b + MAX_ROWS], exact_rows)
                            for b in range(0, x.shape[0], MAX_ROWS)
                        ],
                        axis=0,
                    )
            return stock_call(self, x)

        _PATCHES.setattr(nn.QuantizedLinear, "__call__", call)

        verifier_cls = sv.Qwen3_5BatchInvariantForward
        orig_v = {
            name: getattr(verifier_cls, name)
            for name in ("_linear", "_linears", "quantized_linear", "quantized_argmax")
        }

        def v_linear(self, linear, x):
            if not _STATE["active"]:
                return orig_v["_linear"](self, linear, x)
            return inv_linear(linear, x)

        def v_linears(self, linears, x):
            if not _STATE["active"]:
                return orig_v["_linears"](self, linears, x)
            return inv_linears(linears, x)

        def v_quantized_linear(self, linear, x):
            if not _STATE["active"]:
                return orig_v["quantized_linear"](self, linear, x)
            return inv_linear(linear, x)

        def v_quantized_argmax(self, linear, x, *args, **kwargs):
            if not _STATE["active"]:
                return orig_v["quantized_argmax"](self, linear, x, *args, **kwargs)
            if kwargs.get("token_mask") is not None or (args and args[0] is not None):
                return None
            return mx.argmax(inv_linear(linear, x), axis=-1)

        _PATCHES.setattr(verifier_cls, "_linear", v_linear)
        _PATCHES.setattr(verifier_cls, "_linears", v_linears)
        _PATCHES.setattr(verifier_cls, "quantized_linear", v_quantized_linear)
        _PATCHES.setattr(verifier_cls, "quantized_argmax", v_quantized_argmax)
        _STATE["installed"] = True

    # Decode must take the same forward as verify: no fused greedy shortcut.
    language_model.fused_greedy_decode = None
    logger.info(
        "Batch-invariant decode: %d sg8 + %d packed target projections",
        marked,
        n_packed,
    )
    return {"marked": marked, "packed": n_packed}


def uninstall() -> None:
    """Put back every upstream attribute ``install`` replaced (the next install re-wraps)."""
    _PATCHES.restore()
    _STATE["installed"] = False


install_registry.register("kernels.batch_invariant", uninstall, patches=_PATCHES)
