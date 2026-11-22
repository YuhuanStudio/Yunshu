"""The served kernel stack for a loaded VLM model.

``install`` is the kernel-setup block Engine._build_batch_runner runs for a loaded model: the
Qwen4 lane (configure_lane), or the Qwen3.5-family verify kernels (omlx, row-invariant lane
projections, NAX prefill, BQ32 attention, chunked GDN, split-invariant prefill, the optional ANE FFN
split) with the drafter kernels that follow them. Engine and the M0 round-driver golden harness
(scripts/research/round_driver_golden.py) both call it, so the harness exercises the configuration
that is served. The code moved here unchanged; only its inputs became parameters.
"""

from __future__ import annotations

import dataclasses
import enum
import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from . import settings

# Log records keep the logger name they had inside Engine.
logger = logging.getLogger("yunshu_engine.engine")


class ServingPlan(enum.Enum):
    """Which serving kernel setup ``install`` runs (``serving_plan``)."""

    OWN_FORWARD = "own_forward"  # the family has its own forward and configures itself through its hooks
    VERIFY_STACK = "verify_stack"  # the shared row-invariant verify kernels (a drafter, or a spec-family model)
    NONE = "none"  # nothing to install


def serving_plan(
    own_forward: bool, has_drafter: bool, spec_family: bool
) -> ServingPlan:
    """The setup for a model: its own forward wins; otherwise a drafter or a spec family gets the verify stack."""
    if own_forward:
        return ServingPlan.OWN_FORWARD
    if has_drafter or spec_family:
        return ServingPlan.VERIFY_STACK
    return ServingPlan.NONE


def gdn_prefill_chunked(mode: str) -> bool | None:
    """The ``YUNSHU_PREFILL_GDN`` mode as ``gdn_prefill.install``'s ``chunked`` argument: False for the per-token step
    recurrence (default), True for MLX's chunked one, None when GDN prefill is off (no install, no split mode)."""
    return {"step": False, "chunked": True}.get(mode)


def split_prefill_ready(
    nax_prefill_id: Any,
    attn_prefill_id: Any,
    prefill_gdn: str,
    projections: Iterable[tuple[int, int, int, int, bool]],
    *,
    narrow: int,
    wide: int,
    split_eligible: Callable[[int, int, int, int, int, bool], bool],
) -> bool:
    """Whether the jointly qualified split-invariant prefill kernels can all run: NAX and tile attention engaged,
    the GDN prefill recurrence (the per-token step kernel or the chunked one; ``off`` disables split mode), and every lane projection ``(output_dims, input_dims, bits, group_size, tiled)`` either narrow, wide
    (fixed per-row reductions) or accepted by ``split_eligible`` at 64 rows."""
    return bool(
        nax_prefill_id
        and attn_prefill_id
        and prefill_gdn in ("step", "chunked")
        and all(
            out < narrow
            or out >= wide
            or split_eligible(64, inp, out, bits, group, tiled)
            for out, inp, bits, group, tiled in projections
        )
    )


def drafter_block_size(drafter: Any) -> int:
    """The drafter config's block size, 0 when it has none (an MTP head's config may carry ``block_size=None``)."""
    return int(getattr(getattr(drafter, "config", None), "block_size", 0) or 0)


def default_block(
    block: int | None, has_drafter: bool, draft_kind: str, drafter_block_size: int
) -> int | None:
    """The speculative block when none was given: a DFlash drafter's trained block size, else 6 (the MTP peak of the
    invariant kernels). A given block, or no drafter, keeps ``block``."""
    if block is None and has_drafter:
        if draft_kind == "dflash":
            return int(drafter_block_size) or None
        return 6
    return block


@dataclasses.dataclass
class _Setup:
    """The inputs and running result of one ``install`` call (a route sets ``kernels`` and may change ``block``)."""

    model: Any
    lm: Any
    hooks: Any
    drafter: Any
    draft_kind: str
    model_path: Any
    tokenizer: Any
    driver_lanes: int
    block: int | None
    kernels: dict | None = None


def _route_own_forward(c: _Setup) -> None:
    c.kernels, c.block = c.hooks.configure_serving(c.lm, c.drafter, c.block)
    # the family declares its split-invariant prefill; a family without one keeps its own prefill
    label = c.hooks.install_split_prefill(c.lm)
    if label:
        c.kernels = {**(c.kernels or {}), "split_prefill": label}


def _route_none(c: _Setup) -> None:
    # the generic layer: a family that declares split-invariant prefill installs it here (None: upstream prefill)
    c.hooks.install_split_prefill(c.lm)


def _route_verify_stack(c: _Setup) -> None:
    from .blocks import linear as lane_linear
    from .kernels import arming, attn_prefill, gdn_prefill, nax_prefill

    model, lm, hooks, drafter = c.model, c.lm, c.hooks, c.drafter
    draft_kind, driver_lanes, tokenizer, model_path = (
        c.draft_kind,
        c.driver_lanes,
        c.tokenizer,
        c.model_path,
    )
    block = c.block
    from yunshu_engine.arch.qwen35.kernels.omlx import apply as apply_verify_kernels

    kernels = c.kernels = apply_verify_kernels()
    # Lossless MTP decode: decode and verify share row-invariant kernels,
    # so speculative output == this engine's plain decode. On Qwen3.8-27B
    # (M5 Max) invariant + NAX-packed at block 6 decodes code/prose/json
    # at 88.6/59.9/67.3 tok/s vs 57-67/50-53/58-62 for row-exact kernels
    # at block 3 (the removed row-exact alternative) and
    # 83.8/59.9/66.7 for the non-exact fast verify, with parity on every
    # task (measured on Qwen3.8-27B, 2026-09-28).
    # DFlash verifies through the same target forward, so it gets the
    # same guarantee.
    from .kernels.batch_invariant import install as install_invariant
    from .kernels.batch_invariant import set_active

    # Target projections run TensorFold's row-invariant lane matmul
    # (M5-class tensor ops; sg8 elsewhere). 27B, in-process vs the
    # NAX packed kernel: MTP / DFlash2 decode +0..+17% at 1K-131K
    # with identical tokens, and 0.6 GiB less memory (no repacked copy).
    from .kernels.tensorfold.lane_qmm import ready

    if ready():
        from .blocks import linear as lane_linear

        # (a second convert finds the driver's lanes already in place)
        kernels["lane_linear"] = lane_linear.convert(lm)["converted"] or driver_lanes
        if settings.get("YUNSHU_PREFILL_MATMUL") == "stock":
            arming.set_stock_rows(lane_linear.STOCK_MIN_ROWS)
            # every spec-family size: nax_prefill.eligible() checks each call's shape (was 27B-only)
            if kernels["lane_linear"] and nax_prefill.enable():
                nax_prefill.warmup(
                    {
                        module.bits
                        for _, module in lm.named_modules()
                        if isinstance(module, lane_linear.LaneLinear)
                    }
                )
                kernels["nax_prefill"] = nax_prefill.arithmetic_id()
        kernels["prefill_matmul"] = lane_linear.prefill_kernel_id()
    if not ready():
        from . import fallbacks

        fallbacks.record(
            "linear_rows_sg8",
            "lane_qmm not ready: row-invariant projections run the sg8 kernel (own bits, slower than lane)",
        )
    gdn_chunked = gdn_prefill_chunked(settings.get("YUNSHU_PREFILL_GDN"))
    if gdn_chunked is not None:
        from .kernels import gdn_prefill

        gdn_prefill.install(chunked=gdn_chunked, family=getattr(hooks, "family", None))
    if settings.get("YUNSHU_PREFILL_ATTENTION") == "tile":
        # Bit-identical to stock MLX attention, so no APC key change.
        kernels["attn_prefill"] = (
            attn_prefill.arithmetic_id() if attn_prefill.enable() else None
        )
    from yunshu_engine.arch.qwen35.kernels import omlx as qwen35_omlx

    kernels["invariant"] = install_invariant(
        lm,
        model=model,
        packed=False,
        providers=qwen35_omlx.invariant_providers(),
    )

    # Every prompt piece uses the same arithmetic, while decode and
    # speculative verify retain their own invariant kernels. Only the
    # jointly qualified 27B device/ABI/weight geometry can enter it. The KV precision is
    # not part of it: prefill and the prefix cache stay bf16 whatever the decode rows hold.
    def lane_projections():
        # a generator function: the module walk only starts when the earlier conditions hold, as the old
        # `and` chain did (a generator expression would enumerate the modules when it is built)
        for _, m in lm.named_modules():
            if isinstance(m, lane_linear.LaneLinear):
                yield (m.output_dims, m.input_dims, m.bits, m.group_size, m.tiled)

    split_ready = split_prefill_ready(
        kernels.get("nax_prefill"),
        kernels.get("attn_prefill"),
        settings.get("YUNSHU_PREFILL_GDN"),
        lane_projections(),
        narrow=lane_linear.NARROW,
        wide=100_000,
        split_eligible=nax_prefill.split_eligible,
    )
    # Flash-Next shared gate: row-invariant f32 dot, so a prefill tail == cold prefill.
    from .kernels import sgate_rowwise

    kernels["sgate_rowwise"] = sgate_rowwise.install(lm) or None
    # the family declares how it satisfies the rule (LoadHooks.install_split_prefill): the shared kernels
    # split only when it does
    split_label = hooks.install_split_prefill(lm) if split_ready else None
    gdn_prefill.configure_split(
        bool(split_label), family=getattr(hooks, "family", None)
    )
    if split_label:
        kernels["split_prefill"] = split_label
        logger.info("Split-invariant prefill engaged: NAX/BQ32/GDN, alignment=64")
    if settings.get("YUNSHU_ANE_FFN_SPLIT") == "splash" and split_label:
        from . import ane_ffn_runtime

        runtime = ane_ffn_runtime.install(
            lm,
            Path(
                settings.get("YUNSHU_ANE_FFN_CACHE")
                or Path.home() / ".yunshu" / "ane_cache" / "ffn"
            ),
            str(model_path),
            share=settings.get("YUNSHU_ANE_FFN_SHARE"),
            minimum_rows=settings.get("YUNSHU_ANE_FFN_MIN_ROWS"),
            targets=hooks.ane_ffn_targets(),
        )
        if runtime and settings.get("YUNSHU_ANE_FFN_TRACE"):
            runtime.trace = True
            runtime.split.profile(True)
        kernels["ane_ffn_split"] = ane_ffn_runtime.kernel_suffix() if runtime else None
    # The runner turns them on for spec and lone AR target steps.
    set_active(False)
    if draft_kind == "dflash" and drafter is not None:
        # Reduced candidate vocabulary for the DFlash lattice (draft_vocab.logits_subset).
        from .draft_vocab import DRAFT_VOCAB as DFLASH_KEEP
        from .draft_vocab import install as _install_dflash_vocab

        assert model is not None
        found = _install_dflash_vocab(drafter, lm, DFLASH_KEEP, tokenizer)
        kernels["draft_vocab"] = DFLASH_KEEP if found else None
    if draft_kind == "mtp" and drafter is not None:
        # Copy-row budget for the driver's MTP verify, fused
        # residual+norm layers and a reduced draft vocabulary.
        from yunshu_engine.arch.qwen35 import mtp_lane
        from yunshu_engine.arch.qwen35.kernels import omlx

        from .draft_vocab import DRAFT_VOCAB
        from .draft_vocab import install as install_draft_vocab
        from .kernels import lane_layers

        kernels["copy_rows"] = mtp_lane.set_copy_rows(
            settings.get("YUNSHU_SPEC_COPY_ROWS"),
            mtp_lane.verify_max_rows(bool(kernels.get("lane_linear")), lm),
        )
        kernels["lane_layers"] = lane_layers.install(omlx.invariant_providers().qmm)
        found = install_draft_vocab(drafter, lm, DRAFT_VOCAB, tokenizer)
        kernels["draft_vocab"] = DRAFT_VOCAB if found else None
    # Invariant kernels cost little per extra verify row and peak at 6
    # for MTP. A DFlash drafter proposes a whole block in one forward
    # and upstream adapts the depth to acceptance under this ceiling,
    # so the ceiling is the block it was trained on.
    block = default_block(
        block,
        drafter is not None,
        draft_kind,
        drafter_block_size(drafter),
    )
    c.block = block


# One installer per plan: install() looks the plan up here instead of branching on it.
ROUTES: dict[ServingPlan, Callable[[_Setup], None]] = {
    ServingPlan.OWN_FORWARD: _route_own_forward,
    ServingPlan.NONE: _route_none,
    ServingPlan.VERIFY_STACK: _route_verify_stack,
}


def install(
    model: Any,
    config: dict,
    *,
    drafter: Any,
    draft_kind: str,
    spec_family: bool,
    model_path: Any,
    tokenizer: Any,
    block: int | None = None,
    driver_lanes: int = 0,
    hooks: Any = None,
) -> tuple[dict | None, int | None]:
    """Install the served kernels on a loaded ``model``; return ``(kernels, block)``.

    ``kernels`` is None when this family and drafter combination installs nothing. ``driver_lanes``
    is the lane count Engine converted before the drafter loaded (a second convert then finds
    them in place). ``block`` is the MTP block size; the family's own serving setup and the drafter may change it.
    ``hooks`` are the loaded model's ``LoadHooks`` (an own-forward family configures itself through them).
    """
    from .kernels import sdpa_chunk

    lm = model.language_model
    if hooks is None:  # callers without a loaded engine (the golden harness)
        from .arch import registry

        hooks = registry.load_hooks(config)
    plan = serving_plan(hooks.own_forward, drafter is not None, spec_family)
    setup = _Setup(
        model,
        lm,
        hooks,
        drafter,
        draft_kind,
        model_path,
        tokenizer,
        driver_lanes,
        block,
    )
    # M1-M4 only; bounds the unfused head-dim-256 prefill score matrix
    sdpa_chunk.install()
    # Spec off on a spec family still runs the lane's plain-decode arithmetic
    # (invariant kernels), so spec on == spec off token-for-token.
    ROUTES[plan](setup)
    kernels, block = setup.kernels, setup.block

    if kernels is not None:
        from .kernels import gpu_probe, ragged_attention, variants

        caps = gpu_probe.caps()
        vplan = variants.select(
            caps,
            {
                "linear.prefill": bool(kernels.get("nax_prefill")),
                "attention.prefill": bool(kernels.get("attn_prefill")),
                "attention.verify": ragged_attention.tile_ready(),
            },
        )
        kernels["device"] = caps.fingerprint()
        kernels["variants"] = vplan.describe()
        variants.count(vplan)
        logger.info(
            "Variants (%s) [plan %s]: %s",
            caps.fingerprint(),
            vplan.id(),
            vplan.describe(),
        )
    return kernels, block
