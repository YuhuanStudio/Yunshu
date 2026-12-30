"""The served kernel stack for a loaded VLM model.

``install`` is the kernel-setup block runner_build.build_batch_runner runs for a loaded model: the
Qwen4 lane (configure_lane), or the shared verify kernels (omlx, row-invariant lane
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

from . import engagement, settings

# Log records keep the logger name they had inside Engine.
logger = logging.getLogger("yunshu_engine.engine")


class ServingPlan(enum.Enum):
    """Which serving kernel setup ``install`` runs (``serving_plan``)."""

    # the family has its own forward and configures itself through its hooks
    OWN_FORWARD = "own_forward"
    # the shared row-invariant verify kernels (a drafter, or a spec-family model)
    VERIFY_STACK = "verify_stack"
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
    """The ``YUNSHU_PREFILL_GDN`` mode as ``GDNWindowRecurrence.install``'s ``chunked`` argument: False for the per-token step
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
    return (
        split_prefill_refusal_reason(
            nax_prefill_id,
            attn_prefill_id,
            prefill_gdn,
            projections,
            narrow=narrow,
            wide=wide,
            split_eligible=split_eligible,
        )
        is None
    )


def split_prefill_refusal_reason(
    nax_prefill_id: Any,
    attn_prefill_id: Any,
    prefill_gdn: str,
    projections: Iterable[tuple[int, int, int, int, bool]],
    *,
    narrow: int,
    wide: int,
    split_eligible: Callable[[int, int, int, int, int, bool], bool],
) -> str | None:
    """The joint prefill gate's first refused property (same short-circuit order as admission)."""
    if not nax_prefill_id:
        return "nax_prefill arithmetic id absent (device/ABI or lane projections not admitted)"
    if not attn_prefill_id:
        return "attn_prefill arithmetic id absent (tile attention not admitted)"
    if prefill_gdn not in ("step", "chunked"):
        return f"prefill_gdn={prefill_gdn!r}, requires step or chunked"
    for out, inp, bits, group, tiled in projections:
        if not (
            out < narrow
            or out >= wide
            or split_eligible(64, inp, out, bits, group, tiled)
        ):
            return f"projection K={inp} N={out} bits={bits} group_size={group} tiled={tiled}: split_eligible refused 64 rows"
    return None


def linear_prefill_engaged(kernels: dict, split_label: str | None) -> bool:
    """The Variants plan's ``linear.prefill``: the NAX prefill matmul is engaged. Qwen3.5 / 27B records its arithmetic id in
    ``kernels["nax_prefill"]``; Flash-Next installs its split prefill (stock quantized projections, step GDN kernel) through the split-prefill hook, which
    names its arithmetic in ``split_label`` (that key was never read, so the line printed ``fallback`` while the split prefill was engaged)."""
    return bool(kernels.get("nax_prefill")) or bool(split_label)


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
    split_label: str | None = (
        None  # the family's split-invariant prefill install label (None: not engaged)
    )


def _install_draft_vocab(c: _Setup, kernels: dict) -> None:
    """Reduced candidate vocabulary for the MTP chain and the DFlash lattice (draft_vocab.py), on every family whose
    head is an affine 4/8-bit quantized one: a draft only proposes, so no output changes. One install for all routes."""
    from .draft_vocab import DRAFT_VOCAB, install

    found = install(
        c.drafter, c.lm, DRAFT_VOCAB, c.tokenizer, c.hooks.draft_full_readout(c.lm)
    )
    kernels["draft_vocab"] = DRAFT_VOCAB if found else None


def _report_grouped(what: str, result: dict) -> None:
    if result["certified"] or result["refused"]:
        logger.info(
            "Grouped MoE prefill (%s): %d routed modules certified, refused %s, self-test %.3f s",
            what,
            result["certified"],
            result["refused"],
            result["seconds"],
        )


def _route_own_forward(c: _Setup) -> None:
    c.kernels, c.block = c.hooks.configure_serving(c.lm, c.drafter, c.block)
    if c.drafter is not None and c.draft_kind in ("mtp", "dflash"):
        c.kernels = c.kernels if c.kernels is not None else {}
        _install_draft_vocab(c, c.kernels)
    # the family declares its split-invariant prefill; a family without one keeps its own prefill
    label = c.hooks.install_split_prefill(c.lm)
    c.split_label = label
    if label:
        engagement.count("split_invariant_prefill")
        c.kernels = {**(c.kernels or {}), "split_prefill": label}


def _route_none(c: _Setup) -> None:
    # the generic layer: the model's own forward, no served kernels and no split-invariant prefill
    c.split_label = None


def _route_verify_stack(c: _Setup) -> None:
    from .blocks import linear as lane_linear
    from .kernels import arming, attn_prefill, nax_prefill

    if settings.get("YUNSHU_MLX_INT8_QMM") == "on":
        logger.warning(
            "YUNSHU_MLX_INT8_QMM=on has no effect on this model's prompt speed: its projections run on Yunshu's NAX "
            "kernel, not on MLX's quantized matmul"
        )
    lm, hooks, drafter = c.lm, c.hooks, c.drafter
    draft_kind, driver_lanes, tokenizer, model_path = (
        c.draft_kind,
        c.driver_lanes,
        c.tokenizer,
        c.model_path,
    )
    block = c.block
    from yunshu_engine.kernels.omlx import apply as apply_verify_kernels

    kernels = c.kernels = apply_verify_kernels(
        lm, hooks.exact_speculative_verifier(lm), drafter
    )
    # Lossless MTP decode: decode and verify share row-invariant kernels, so speculative output == this engine's
    # plain decode (DFlash verifies through the same target forward). The row-invariant projections are the lane
    # matmul converted below (blocks/linear.convert; TensorFold's lane_qmm, 27B: +0..+17% decode over the earlier
    # sg8 + NAX-packed route with identical tokens); batch_invariant keeps the providers and the installed flag.
    from .kernels.batch_invariant import install as install_invariant

    # Target projections run TensorFold's row-invariant lane matmul
    # (M5-class tensor ops; sg8 elsewhere). 27B, in-process vs the
    # NAX packed kernel: MTP / DFlash2 decode +0..+17% at 1K-131K
    # with identical tokens, and 0.6 GiB less memory (no repacked copy).
    from .kernels.tensorfold.lane_qmm import ready

    if ready():
        from .blocks import linear as lane_linear

        # (a second convert finds the driver's lanes already in place)
        # the routed kernels read a sparse block's shared expert in the stock layout, together with the experts
        skip = c.hooks.stock_layout_paths(lm)
        converted = lane_linear.convert(lm, skip=skip)["converted"]
        kernels["lane_linear"] = converted or driver_lanes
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
        from . import arithmetic_id
        from .arch.plan import EMPTY_PLAN

        kernels["prefill_matmul"] = arithmetic_id.linear_id(EMPTY_PLAN)
    if not ready():
        from . import fallbacks

        fallbacks.record(
            "linear_rows_sg8",
            "lane_qmm not ready: row-invariant projections run the sg8 kernel (own bits, slower than lane)",
        )
    gdn_chunked = gdn_prefill_chunked(settings.get("YUNSHU_PREFILL_GDN"))
    if gdn_chunked is not None:
        from .blocks.gdn_window import GDNWindowRecurrence

        GDNWindowRecurrence.install(
            chunked=gdn_chunked, family=getattr(hooks, "family", None), model=lm
        )
    if settings.get("YUNSHU_PREFILL_ATTENTION") == "tile":
        # Bit-identical to stock MLX attention, so no APC key change.
        kernels["attn_prefill"] = (
            attn_prefill.arithmetic_id() if attn_prefill.enable(lm) else None
        )
    from yunshu_engine.kernels import omlx as omlx_kernels

    kernels["invariant"] = install_invariant(
        lm,
        providers=omlx_kernels.invariant_providers(),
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
    if not split_ready:
        from . import fallbacks

        reason = split_prefill_refusal_reason(
            kernels.get("nax_prefill"),
            kernels.get("attn_prefill"),
            settings.get("YUNSHU_PREFILL_GDN"),
            lane_projections(),
            narrow=lane_linear.NARROW,
            wide=100_000,
            split_eligible=nax_prefill.split_eligible,
        )
        fallbacks.record(
            "split_prefill_refused", reason, expected=not kernels.get("nax_prefill")
        )
        engagement.count("split_prefill_refused")
    # Flash-Next shared gate: row-invariant f32 dot, so a prefill tail == cold prefill.
    from .kernels import sgate_rowwise

    kernels["sgate_rowwise"] = sgate_rowwise.install(lm) or None
    # the family declares how it satisfies the rule (LoadHooks.install_split_prefill): the shared kernels
    # split only when it does
    split_label = hooks.install_split_prefill(lm) if split_ready else None
    c.split_label = split_label
    if split_label:
        engagement.count("split_invariant_prefill")
        kernels["split_prefill"] = split_label
        logger.info("Split-invariant prefill engaged: NAX/BQ32/GDN, alignment=64")
    if settings.get("YUNSHU_ANE_FFN_SPLIT") == "splash" and split_label:
        from . import ane_ffn_runtime

        runtime = ane_ffn_runtime.install(
            lm,
            Path(
                settings.get("YUNSHU_ANE_FFN_CACHE")
                or settings.state_dir() / "ane_cache" / "ffn"
            ),
            str(model_path),
            share=settings.get("YUNSHU_ANE_FFN_SHARE"),
            minimum_rows=settings.get("YUNSHU_ANE_FFN_MIN_ROWS"),
            targets=hooks.ane_ffn_targets(),
        )
        if runtime and settings.get("YUNSHU_ANE_FFN_TRACE"):
            runtime.trace = True
            runtime.split.profile(True)
        kernels["ane_ffn_split"] = (
            ane_ffn_runtime.kernel_suffix(lm) if runtime else None
        )
    # Serving decode and verify run the row-invariant lane / window kernels of the round driver; batch_invariant
    # keeps ``installed`` + the providers (guided rows' serial scope, the tree-verify gate).
    if draft_kind in ("mtp", "dflash") and drafter is not None:
        _install_draft_vocab(c, kernels)
    if draft_kind == "mtp" and drafter is not None:
        hooks.configure_mtp_lane(lm, drafter, kernels, tokenizer)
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
    from .kernels import norm_dtype

    narrowed = norm_dtype.serve(lm)
    if narrowed:
        logger.info("fp32-weight norms returning the activations' dtype: %d", narrowed)
    # M1-M4 only; bounds the unfused head-dim-256 prefill score matrix
    sdpa_chunk.install()
    # Spec off on a spec family still runs the lane's plain-decode arithmetic
    # (invariant kernels), so spec on == spec off token-for-token.
    ROUTES[plan](setup)
    # the generic layer; the packed Qwen3.5 stack and Flash-Next's own forward keep their expert paths
    # routed MoE prefill: before a routed module may take the grouped GEMM, the first of its projection shape is
    # compared with its own call on its own weights, whatever the family
    from .blocks import mlp_experts
    from .kernels import moe_prefill, router_fp32

    # every MoE router in fp32 (before moe_rows parks the blocks: its stacked call goes through these classes)
    router_fp32.install(lm)
    if drafter is not None:
        router_fp32.install(drafter)

    _report_grouped("target", moe_prefill.certify_model(lm))
    if (
        drafter is not None
    ):  # a head with routed layers of its own (Flash-Next's MTP block) prefills through them too
        _report_grouped("drafter", moe_prefill.certify_model(drafter))
    if plan is ServingPlan.NONE:
        found = mlp_experts.install(lm)
        if found["fused_experts"] or found["refused"]:
            logger.info(
                "Fused experts: %d switch modules on the tuned kernels, refused %s",
                found["fused_experts"],
                found["refused"],
            )
    else:
        mlp_experts.install(lm, short=False)
    kernels, block = setup.kernels, setup.block
    hooks.split_label = setup.split_label

    if kernels is not None:
        from .kernels import gpu_probe, ragged_attention, variants

        caps = gpu_probe.caps()
        vplan = variants.select(
            caps,
            {
                "linear.prefill": linear_prefill_engaged(kernels, setup.split_label),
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


# B-362: the status route shows these beside the internal kernel names so an operator can read which
# fast path a loaded model carries, in words. Only the compute paths an operator would recognise;
# ``device`` (a hardware fingerprint), ``variants`` (an internal kernel plan) and ``prefill_matmul`` (the name of the
# prompt's arithmetic, set on every model) are not user paths.
_PATH_WORDS = {
    "nax_prefill": "Reads the prompt on the M5's matrix units",
    "attn_prefill": "Reads the prompt with one fused attention kernel",
    "split_prefill": "A prompt read in pieces, or continued from the cache, takes the kernels of one read at once",
    "invariant": "One request and several at once take the same decode kernels",
    "lane_linear": "Decodes on the M5's matrix units",
    "draft_vocab": "Drafts over a smaller vocabulary",
    "sgate_rowwise": "Weighs the shared expert row by row",
    "ane_ffn_split": "The Neural Engine takes part of the prompt (opt-in, lossy)",
}


def describe(kernels: dict | None, block: int | None) -> dict | None:
    """The per-model fast-path inventory for the status route (B-362): which serving kernels are
    installed on this model, each with a line of user words beside its internal name. ``None`` when
    the family installed nothing, so the model row carries no inventory. No cost: it reads the dict
    ``install`` already returned, nothing per token."""
    if not kernels:
        return None
    installed = [
        {"path": name, "what": words}
        for name, words in _PATH_WORDS.items()
        if kernels.get(name)
    ]
    report: dict[str, Any] = {"installed": installed}
    if block:
        report["block"] = int(block)
    return report
