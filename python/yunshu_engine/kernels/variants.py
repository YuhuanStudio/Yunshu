"""Per-op hardware variants: which implementation of each matrix-class op a device runs (docs/research/modv2/HW_VARIANTS.md).

An op has a ``nax`` variant (the M5's matrix units, MLX's NAX kernels or ours) and a ``simd`` side that is either another implementation or a declared
``Fallback`` (exact, slower or less reusing). ``select`` builds the immutable ``VariantPlan`` once at load from the device's ``DeviceCaps`` and what the
kernel modules actually engaged; the plan is logged once, engagement-counted, and its id names the device's arithmetic next to the APC kernel id.

``compose_kernel_id`` is the APC / SSD arithmetic key of a prefill (it moved here from ``Engine._prefill_kernel_id`` unchanged: the M5 plan's key is
byte-identical to the one the engine wrote before, so no stored state is invalidated)."""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Callable, Mapping
from typing import Any

from .gpu_probe import DeviceCaps


@dataclasses.dataclass(frozen=True)
class Fallback:
    """A declared plan where no invariant simd variant exists: exact output, with the cost stated."""

    reason: str
    cost: str
    exact: bool = True


@dataclasses.dataclass(frozen=True)
class Variant:
    name: str  # short id used in logs and the plan id
    impl: (
        str | None
    )  # "python-relative file::qualname" of our implementation, None when MLX's own kernel runs
    requires: Callable[[DeviceCaps], bool]  # a pure function of the device


@dataclasses.dataclass(frozen=True)
class Op:
    name: str
    contract: str  # what both sides keep (HWV-1)
    nax: Variant
    simd: Variant | Fallback


def _nax(c: DeviceCaps) -> bool:
    return c.nax_qualified


def _fragments(c: DeviceCaps) -> bool:
    return c.m5_fragments


def _physical(c: DeviceCaps) -> bool:
    return c.generation is not None and not c.paravirtual


def _pre_nax(c: DeviceCaps) -> bool:
    return c.pre_nax


def _not_fragments(c: DeviceCaps) -> bool:
    return _physical(c) and not c.m5_fragments


K = "yunshu_engine/kernels/"
OPS: dict[str, Op] = {
    op.name: op
    for op in (
        Op(
            "linear.rows",
            "a row's bits do not depend on the other rows in the call (decode, verify, draft); when lane_qmm.ready() is False the row-invariant "
            "projections run the sg8 kernel (batch_invariant.invariant_linear), counted as fallback linear_rows_sg8: own bits, 0.13 vs 0.08 ms for 27B gate/up at 4-8 rows (N-4 probe)",
            Variant("lane-m5", K + "tensorfold/lane_qmm.py::lane_matmul", _fragments),
            Variant(
                "lane-portable",
                K + "tensorfold/lane_qmm.py::lane_matmul",
                _not_fragments,
            ),
        ),
        Op(
            "linear.prefill",
            "a token's bits do not depend on how the prompt was cut (split invariance) where the plan claims it",
            Variant("nax-atoms", K + "nax_prefill.py::matmul", _nax),
            Fallback(
                "stock QMM above the stock-rows threshold with grid-aligned checkpoints (no split-invariant prefill without NAX)",
                "less prefix reuse; the invariant lane arm (LaneLinear.lane_only) measured 0.877x / 0.868x of stock end to end at 2048 / 4096 rows on an M3 Max "
                "(HWV-2, hwv2_m3_gemm.py), adoption pending",
            ),
        ),
        Op(
            "moe.prefill",
            "none claimed (upstream's gather is row-count dependent from 3 rows, PREFIX_EXACTNESS J-1)",
            Variant("gather-nax", None, _nax),
            Variant("gather-simd", None, _physical),
        ),
        Op(
            "attention.prefill",
            "bit-identical to MLX's own attention for the shape",
            Variant("attn-bq32", K + "attn_prefill.py::attend", _nax),
            Variant("sdpa-chunk", K + "sdpa_chunk.py::install", _pre_nax),
        ),
        Op(
            "attention.verify",
            "each token's bits equal a one-token decode (the ragged contract)",
            Variant(
                "ragged-tile",
                K + "ragged_attention.py::ragged_decode_attention",
                _fragments,
            ),
            Variant(
                "ragged-auto",
                K + "ragged_attention.py::ragged_decode_attention",
                _physical,
            ),
        ),
        Op(
            "gdn.chunk",
            "chunked recurrence rounds differently from the step kernel (one ulp, documented); only the step kernel is cut-invariant",
            Variant("gdn-chunk-nax", K + "gdn_prefill.py::chunked_padded", _nax),
            Variant("gdn-step", K + "gdn_prefill.py::step_kernel", _physical),
        ),
        Op(
            "sdpa.chunk",
            "the unfused fallback's arithmetic per row, in score-bounded chunks",
            Variant("off", None, _nax),
            Variant("sdpa-chunk", K + "sdpa_chunk.py::install", _pre_nax),
        ),
        Op(
            "qsa.prefill",
            "a row's result does not depend on how the prompt is chunked",
            Variant(
                "qsa-tensor-units",
                "yunshu_engine/arch/qwen4/kernels/qsa_sparse_prefill.py::ready",
                _fragments,
            ),
            Variant("qsa-upstream", None, _physical),
        ),
        Op(
            "packed.linear",
            "row-exact packed 4-bit projections for verify windows",
            Variant(
                "packed-nax",
                "yunshu_engine/arch/qwen35/kernels/omlx/qwen35_packed_linear.py::PackedLinear",
                _nax,
            ),
            Variant(
                "row-exact-qmv",
                "yunshu_engine/arch/qwen35/kernels/omlx/row_exact_qmv.py::rows_qmv",
                _physical,
            ),
        ),
    )
}


@dataclasses.dataclass(frozen=True)
class VariantPlan:
    caps_fingerprint: str
    chosen: Mapping[
        str, str
    ]  # op name -> variant name ("nax" side name, "simd" side name, or "fallback")

    def describe(self) -> str:
        return " ".join(f"{op}={self.chosen[op]}" for op in OPS)

    def id(self) -> str:
        return hashlib.sha256(
            (self.caps_fingerprint + "|" + self.describe()).encode()
        ).hexdigest()[:12]


def select(caps: DeviceCaps, engaged: Mapping[str, bool] | None = None) -> VariantPlan:
    """The plan for a device. ``engaged`` is what the kernel modules report they installed (``{"linear.prefill": nax_prefill.enabled(), ...}``): a
    module that refused (a failed ABI check, a setting) leaves its op on MLX's own kernel ("stock") or the declared fallback whatever the caps allow; an op not reported follows the caps."""
    engaged = engaged or {}
    chosen: dict[str, str] = {}
    for name, op in OPS.items():
        if op.nax.requires(caps) and engaged.get(name, True):
            chosen[name] = op.nax.name
        elif op.nax.requires(caps):
            chosen[name] = (
                "fallback" if isinstance(op.simd, Fallback) else "stock"
            )  # our NAX implementation refused: MLX's own kernel runs
        elif isinstance(op.simd, Fallback):
            chosen[name] = "fallback"
        elif op.simd.requires(caps):
            chosen[name] = op.simd.name
        else:
            chosen[name] = (
                "stock" if _physical(caps) else "none"
            )  # neither of our variants applies (e.g. an MLX older than the qualified one): MLX's own kernel
    return VariantPlan(caps.fingerprint(), chosen)


def count(plan: VariantPlan) -> None:
    """One engagement counter per op: ``variant.<op>.<name>`` (a silent fallback is a visible counter, not a missing speed-up)."""
    from .. import engagement

    for op, name in plan.chosen.items():
        engagement.count(f"variant.{op}.{name}")


def compose_kernel_id(
    *, matmul: str, gdn: str, single_row: str, grid: str, ane: str
) -> str:
    """The APC / SSD arithmetic key of a prefill: ``matmul+gdn`` then the single-row, grid / split and ANE tags (byte for byte what
    ``Engine._prefill_kernel_id`` composed before)."""
    return f"{matmul}+{gdn}{single_row}{grid}{ane}"


def describe_caps_and_plan(caps: DeviceCaps, plan: VariantPlan) -> dict[str, Any]:
    return {
        "device": caps.fingerprint(),
        "plan": plan.id(),
        "variants": plan.describe(),
    }
