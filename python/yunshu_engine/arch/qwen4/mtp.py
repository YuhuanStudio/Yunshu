# Upstream (inspired): Blaizzy/mlx-vlm (MIT) speculative/drafters/qwen4_exp_mtp @ 92b31ad3
"""Qwen4 native MTP family: upstream HC/QSA head and invariant verifier.

Do not install the Qwen3.5 lane patches on this family. Its target verifier
captures GDN, QSA indexer and PLE history in upstream speculative transactions.
"""

from typing import Any

from yunshu_engine.mtp_checkpoint import MTP_TENSOR_PREFIXES

# Fused expert tensors are split into switch_mlp projections by the drafter's
# sanitize() (upstream b7c82763's MTP_EXPERT_PROJECTIONS, the same mapping); a
# per-layer quantization override written against the fused source path has to
# be inherited by the split targets, or the load predicate never finds it.
MTP_EXPERT_PROJECTIONS = {
    "layers.0.mlp.experts.gate_up_proj": (
        "layers.0.mlp.switch_mlp.gate_proj",
        "layers.0.mlp.switch_mlp.up_proj",
    ),
    "layers.0.mlp.experts.down_proj": ("layers.0.mlp.switch_mlp.down_proj",),
}


def _remap_mtp_quantization(quantization: dict) -> dict:
    """Remap the MTP head's prefixed per-layer quantization entries to drafter-relative keys.

    Mirrors upstream mlx-vlm's ``_remap_mtp_quantization`` (cc939cce +
    b7c82763): entries written under any of MTP_TENSOR_PREFIXES become
    relative keys — the load predicate sees post-sanitize module paths — and
    an override written against a fused expert source path is inherited by
    the switch_mlp targets sanitize() splits it into (an explicit target entry
    wins). Unprefixed keys pass through untouched.
    """
    remapped = {}
    for key, value in quantization.items():
        for prefix in MTP_TENSOR_PREFIXES:
            if key.startswith(prefix):
                remapped[key[len(prefix) :]] = value
                break
    for source, targets in MTP_EXPERT_PROJECTIONS.items():
        if source in remapped:
            for target in targets:
                remapped.setdefault(target, remapped[source])
    return {**quantization, **remapped}


def load_native_head(
    config: dict, weights: dict | None, *, direct_norms: bool = False
) -> Any:
    """Strictly load the retained head, respecting mixed per-module quantization."""
    import mlx.core as mx

    from yunshu_engine.arch.qwen4.family import qwen4_drafter_classes
    from yunshu_engine.head_loading import load_quantized_head

    Qwen4ExpMTPConfig, Qwen4ExpMTPDraftModel = qwen4_drafter_classes()

    if not weights:
        raise ValueError("Qwen4 MTP selected without retained native head weights")
    drafter = Qwen4ExpMTPDraftModel(
        Qwen4ExpMTPConfig.from_dict({"text_config": config["text_config"]})
    )
    weights = drafter.sanitize(weights)
    from yunshu_engine.arch.qwen4.norms import normalize

    normalize(drafter, weights, direct=direct_norms)
    quant = _remap_mtp_quantization(
        config.get("mtplx_mtp_quantization") or config.get("quantization") or {}
    )

    def predicate(path, module):
        if f"{path}.scales" not in weights:
            return False
        # The remap makes every prefixed form (including the Qwen4-MLX-pack
        # language_model.model.mtp.*) and the fused-expert source paths
        # resolvable at the drafter-relative module path.
        override = quant.get(path)
        if isinstance(override, dict):
            return override
        # Mixed packs sometimes describe their head incorrectly. Infer affine
        # geometry from the module's unquantized width and stored tensor shape.
        width = module.weight.shape[-1]
        packed = weights[f"{path}.weight"].shape[-1]
        groups = weights[f"{path}.scales"].shape[-1]
        bits, remainder = divmod(packed * 32, width)
        group_size, group_remainder = divmod(width, groups)
        if remainder or group_remainder or bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError(f"Unsupported Qwen4 MTP quantization geometry: {path}")
        return {"bits": bits, "group_size": group_size, "mode": "affine"}

    load_quantized_head(drafter, weights, predicate, "Qwen4 MTP head")
    # Allow explicit 2/3/4-depth experiments; upstream otherwise ignores the
    # caller's block and always applies its own adaptive ceiling.
    drafter.prefer_requested_block_size = True
    # The process-global Qwen3.5 early-absorb patch uses this capability to
    # intercept serving. Qwen4 keeps the native loop even after another load.
    drafter.supports_greedy_draft_argmax = False
    # nn.Module starts in training mode and the oMLX routed-decode plan refuses a training block: without this every draft
    # step's MoE ran the upstream path (production counters 12-21: ~58K single-row and ~126K window declines)
    drafter.eval()
    mx.eval(drafter.parameters())
    return drafter


# modules whose fused kernels (hyper-connection, MoE router/experts, PLE) read the raw quantized tensors
DENSE_SKIP = ("hyper_connection", "shared_expert", "switch_mlp", ".ple.", ".mlp.gate")
STOCK_ROWS = 32  # lane projections serve calls up to this many rows (decode, MTP / draft verify); prefill chunks stay stock


def lane_projections(lm: Any, *, head: bool, group: bool = True) -> dict:
    """Run the dense quantized projections as the row-invariant lane matmul (``kernels.lane_linear``).

    Upstream's verify forward computes every dense projection of T rows as T singleton ``gather_qmm`` calls so
    that each row gets the one-row decode bits; the weight is read once per row, so T rows cost T-fold dense
    traffic (27B-sized Flash-Next dense side: 1 / 1.4 / 2.4 / 8.1 x the one-row time at 1 / 2 / 4 / 16 rows). The
    lane matmul gives a row the same bits at any row count and reads the weight once. Decode, verify and
    drafting all run through these modules, so speculative output equals plain decode. ``head`` also converts
    the LM head (used when upstream's fused head kernel does not take the checkpoint's head format).
    Calls wider than STOCK_ROWS (prefill chunks) run MLX's quantized matmul on a transient stock-layout copy."""
    from yunshu_engine.blocks import linear as lane_linear
    from yunshu_engine.kernels import arming
    from yunshu_engine.kernels.tensorfold import lane_qmm

    if not hasattr(lm, "named_modules") or not lane_qmm.ready():
        return {}
    report = lane_linear.convert(lm, skip=DENSE_SKIP + (() if head else ("lm_head",)))
    arming.set_stock_rows(STOCK_ROWS)
    if group:
        from yunshu_engine.kernels import lane_virtual

        from .bindings import prepare

        lane_virtual.install_qwen4(prepare(lm)[0])
    from yunshu_engine import arithmetic_id
    from yunshu_engine.arch.plan import EMPTY_PLAN

    return {
        "lane_linear": report["converted"],
        "lane_skipped": len(report["skipped"]),
        "prefill_matmul": arithmetic_id.linear_id(EMPTY_PLAN),
    }


def exact_head_serves_every_width(head: Any) -> bool:
    """True when upstream's exact head kernel reads this head at every token count we serve.

    Two different questions, and only the first one is about support. ``supports_optimized_affine_head`` asks
    whether upstream can read the bits at all; ``_can_optimized_affine_linear`` asks whether its kernel can read
    *this many tokens in one call*, and it refuses a 2-, 3- or 6-bit affine weight above four tokens. Beyond that
    width ``_target_verify_linear`` falls back to one singleton ``gather_qmm`` per row, which reads the whole
    weight once per row. Measured on the official Qwen4-35B-A3B-oQ4e-mtp head (K 2048, N 248320, group size 64,
    affine, 0.385 GiB read per call; rsi/results/s148-1228/headshapes, mlx-vlm 0.8.6, one head call in isolation,
    median of 7 rounds, whole-batch eval):

    ========= ======= ======= ======= =======
    rows        lane    exact   native  single
    ========= ======= ======= ======= =======
    1           0.90    0.90    0.86    0.91
    2           0.97    1.02    0.94    1.83
    4           1.00    1.59    1.11    3.65
    8           1.08      -     1.04    6.82
    ========= ======= ======= ======= =======

    ms per call. The lane matmul is the fastest head whose result does not depend on how many rows share the
    call (native and the singleton loop are not row-invariant: two captures of the same tree differ at 25 % of
    the ``lp`` values, rsi/READY-S148.md), so one lane head for every row count is both the fast choice and the
    only choice that keeps decode, verify and shared-batch rows in agreement. Upstream serving the bits therefore
    says nothing: at 8 rows the exact path costs 6.6 ms against lane's 1.1."""
    from mlx_vlm.models.quantized_verifier import supports_optimized_affine_head

    if not supports_optimized_affine_head(head):
        return False
    return getattr(head, "bits", 0) not in (2, 3, 6)


def adapt_head(lm: Any) -> bool:
    """Give the LM head a row-invariant lane matmul when that is what serves the shapes we run.

    The decision is made by the width and the row counts, not by whether upstream takes the bits: a head upstream
    reads at every width keeps its own kernel, and a 2-, 3- or 6-bit head gets the lane matmul because upstream's
    exact kernel refuses it above four tokens per call and the per-row fallback it then runs is 6x slower than
    lane at 8 rows (the table and the reasoning are in ``exact_head_serves_every_width``). That is the case the
    official Qwen4-35B-A3B-oQ4e-mtp pack is in: K 2048, N 248320, group size 64, affine. mlx-vlm 0.8.4 hardcoded
    4, 5 and 8 in ``supports_optimized_affine_head`` so the lane head was installed there for a different reason,
    and 0.8.6 gates on ``AFFINE_BITS`` instead, which made the head look served while every step of four rows or
    more got slower (conc_decode:4 60.2 -> 45.4 tok/s a row). The lane matmul reads 2..8-bit affine weights and a
    row's result does not depend on how many rows share the call, so decode, verify and shared-batch rows still
    agree. True when swapped."""
    import mlx.nn as nn

    head = getattr(lm, "lm_head", None)
    if not isinstance(head, nn.QuantizedLinear) or exact_head_serves_every_width(head):
        return False
    from yunshu_engine.blocks import linear as lane_linear

    if not lane_linear.eligible(head):
        return False
    lm.lm_head = lane_linear.LaneLinear.from_quantized(head)
    return True


def configure_lane(lm: Any, drafter: Any, block: int | None) -> tuple[dict, int | None]:
    """Keep plain decode and verify on one family-specific arithmetic.

    Upstream's singleton qmv arithmetic; a head whose width upstream's exact kernel does not serve at every token
    count we run (the 6-bit head of the official Qwen4 pack) gets a lane LM head only (adapt_head), whatever
    ``_supports_batch_invariant_decode`` claims. Lane dense projections for decode / verify /
    drafting were measured on Flash-Next (slicek-fn-lane-decode3, 2026-11-19, DFlash-drafted) and lost: decode
    prose -8.2 %, zh -11.8 %,
    ttft_warm@70 +34.8 %; code +6.0 % did not make up for it, so the flag that selected them was deleted."""

    if getattr(getattr(drafter, "config", None), "target_layer_ids", None):
        from yunshu_engine.arch.qwen4.dflash import install

        install(lm)
    required = ("speculative_verify_hidden", "speculative_draft_hidden")
    if not all(callable(getattr(lm, name, None)) for name in required):
        raise RuntimeError("mlx-vlm lacks the Qwen4 hyper-state speculative verifier")
    supports = getattr(lm, "_supports_batch_invariant_decode", None)

    def head_supported() -> bool:
        return callable(supports) and bool(supports())

    head_ok = head_supported()
    kernels: dict = {"qwen4_native": True}
    # The head is decided first and on its own: a head upstream reads at every width is left alone even when
    # ``head_supported()`` is already true, which is the case mlx-vlm 0.8.6 reports for the 6-bit pack.
    if adapt_head(lm):
        head_ok = head_supported()
        kernels["lane_head"] = True
    if not head_ok:
        kernels.update(lane_projections(lm, head=True))
        if not kernels.get("lane_linear"):
            raise RuntimeError("Qwen4 target cannot use batch-invariant plain decode")
        head_ok = head_supported()
    if not head_ok:
        raise RuntimeError("Qwen4 target cannot use batch-invariant plain decode")
    # Block includes the target seed: two rows propose one draft token.  Measured on Flash-Next oQ4e
    # (2026-10 Flash-Next draft-acceptance runs): the first draft is accepted 70-81% of the time, later ones 22-48%,
    # and every extra verify row reads more distinct experts, so block 2 decodes fastest at 1K and 8K.
    return kernels, (2 if block is None and drafter is not None else block)
