"""Builds the runner that serves every request of a loaded model (moved out of ``Engine``, MODV2 MS-019).

``build_batch_runner`` is the load-time wiring of the serving path: kernel setup, the speculative-decode choice, the APC
manager, the memory gate and the round driver with its layer. It reads and sets the loaded engine's state (the engine is
passed in); the slice loop the runner runs on is ``slice_host.SliceHost``.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

from . import fallbacks, settings
from .arch import registry

logger = logging.getLogger(
    "yunshu_engine.engine"
)  # the engine's log channel (the load lines scripts read)

# YUNSHU_APC_PERSIST=store: a tip that adds fewer tokens than this to what is on disk is not rewritten (a crash
# re-prefills at most this many; estimated from a replay of a week of logged writes to save 54% of the bytes written; not measured)
PERSIST_MIN_GAIN_TOKENS = 8192


def reclaim_apc(apc, want: int) -> int:
    """The ledger's APC source: bytes the SSD writer still holds are on their way, and asked again at once (as the
    ledger does after a shed that "freed") it would empty the tier."""
    rest = want - getattr(apc, "coming_bytes", lambda: 0)()
    return int(apc.shed_ram(rest)) if rest > 0 else 0


def note_missing_mtp_head(problem: str | None) -> None:
    """A speculative family whose checkpoint has no usable MTP head (and no DFlash drafter) decodes plain: logged and
    counted as the fallback ``mtp_head_missing`` (EN-135), never silent."""
    if problem is None:
        return
    logger.warning(
        "Checkpoint has no detectable MTP head (and no DFlash drafter): %s", problem
    )
    fallbacks.record("mtp_head_missing", problem)


def note_drafting_off(choice, problem: str | None) -> None:
    """Drafting is off for a speculative family: a missing MTP head is a counted fallback, unless the user switched drafting off
    (``YUNSHU_DRAFT=off`` is a choice, not a fallback: the head is not looked for)."""
    if choice.reason != "YUNSHU_DRAFT=off":
        note_missing_mtp_head(problem)


def apc_prefill_stride(
    spec_family: bool,
    invariant: bool,
    own_prefill_grid: bool,
    step: int,
    generic: bool = False,
) -> int:
    """APC checkpoint grid: checkpoints sit only where a cold run of the same request also ends a forward.

    Invariant kernels (Qwen3.5) make that hold at any split. A family with its own packed forward whose
    prefill is not split-invariant (a ``LoadHooks.own_forward`` arch) needs the grid: with stride 0 a turn-2 hit restored at the
    turn-1 prompt end, the tail was prefilled as one span the cold run never had, and logprobs
    drifted (|dlp| 0.05 at 32K; tokens equal). The generic layer (the model's own stock forward) is no more
    split-invariant than such a family, so it takes the same grid."""
    grid = generic or (spec_family and (invariant or own_prefill_grid))
    if grid:
        from . import engagement

        engagement.count("prefill_stride_rule")
    return step if grid else 0


def _declare_layer_blocks(eng: Any, layer: Any) -> dict[str, dict[str, Any]]:
    """MODM P0: declare, per layer of the plan, the shared block / serving mechanism / native fallback (with its
    reason) that runs it; native layers are counted fallbacks and the summary lands in the engine stats."""
    from .arch.plan import EMPTY_PLAN
    from .blocks import declare
    from .blocks.registry import MODULES

    plan = eng._key_plan()
    adapter = getattr(layer, "adapter", None)
    name = getattr(adapter, "name", "layer")
    if (
        plan is EMPTY_PLAN
    ):  # the plan could not be built (plan_build_failed is counted too): never a silent no-declaration
        fallbacks.record(
            "layer_declaration_missing", f"{name}: no layer plan to declare"
        )
        return {}
    binds: Any = getattr(adapter, "binds", frozenset())
    bound = getattr(layer, "bound", None)
    if (
        name == "dense"
    ):  # the dense decode set runs every registered kind (and its plain GQA / SwiGLU path) itself
        from .round_driver import dense

        binds = {
            (block, choice.kind)
            for spec in plan.layers
            for block, choice in spec.blocks()
            if block != "kv" and dense._executable(block, choice.kind)
        }
        bound = None
    return declare.report(
        declare.declare_layers(
            plan,
            binds=binds,
            registered=MODULES.keys(),
            serves=getattr(adapter, "serves", {}),
            bound=bound,
            bind_keys=getattr(adapter, "binds", frozenset()),
        ),
        logger,
        name,
    )


def generic_draft_mode(drafters, ngram_default: bool) -> str | None:
    """The row drafter a generic-layer runner draws from, named as its engaged log line reports it (None: no drafting)."""
    head = getattr(drafters, "head", None)
    for name, obj in (
        ("assistant", getattr(drafters, "assistant", None)),
        ("draftlm", getattr(drafters, "draft_lm", None)),
        (getattr(head, "label", "head"), head),
    ):
        if obj is not None:
            return name
    return "ngram" if ngram_default else None


def _prefill_step(traits: Any, default: int) -> int:
    """The prefill step a family's Traits declare; ``default`` when it declares none."""
    return traits.prefill_step or default


def _max_draft(traits: Any, block: int | None) -> int | None:
    """Drafts per round for a family whose Traits set a block offset; None when it sets none."""
    off = traits.draft_block_offset
    return None if off is None else max(0, int(block or 2) - off)


def _round_prefill_chunk() -> int:
    """Prompt tokens per round-driver prefill atom (one definition: round_driver/driver.py CHUNK).
    A decoding row only steps between prefill forwards, so small atoms keep it running beside a
    long prompt (Qwen3.8-27B, M5 Max: 512 -> 6 tok/s, 128 -> 24 tok/s for one MTP row beside an
    8K prompt). The atom grid is fixed per prompt, so output never depends on what else runs."""
    from .round_driver.driver import CHUNK

    return CHUNK


def _configure_runner_memory(
    eng: Any, runner: Any, *, measure: bool, packed_chunk: int | None = None
) -> str:
    """Admission and ledger ownership apply to the virtual stock driver too."""
    runner.memory_gate = eng._build_memory_gate(
        measure=measure, packed_chunk=packed_chunk
    )
    if runner.memory_gate is not None:
        runner.memory_gate.held_release = runner.retained_reply_bytes
    owner = getattr(eng, "_model_path", None) or "engine"
    runner.register_ledger_source(
        f"held_reply:{owner}",
        runner.retained_reply_bytes,
        lambda _want: runner.release_held_decode(),
        order=2,
    )
    runner.register_committed_source(f"llm:{owner}")
    runner.weights_lease = lambda: getattr(eng, "weights_lease", None)
    return str(owner)


def build_batch_runner(eng: Any, model_path: str):
    """Build the runner that serves every request of this model.

    APC (prefix cache, ``YUNSHU_APC_MEMORY_GB``; 0 disables it) for every
    family whose cache has no sliding window. Speculative decoding
    (checkpoint MTP head, or ``YUNSHU_DRAFT``) and its verify kernels are
    Qwen3.5-family only (an arch manifest with SPEC_MTP / SPEC_DFLASH); ``YUNSHU_MTP=0`` disables the
    MTP draft.
    """
    from .batch_runner import BatchRunner
    from .kernels import gpu_probe, nax_prefill
    from .memory_admission import PREFILL_STEP
    from .utils.hardware import is_paravirtual_metal

    gpu_probe.log_nax_note()  # an M5 on a macOS without NAX kernels runs, slower: say so once at load

    nax_prefill.disable()
    from .kernels import gdn_prefill

    gdn_prefill.disable()
    from .kernels import attn_prefill

    attn_prefill.disable()
    from .kernels import arming as lane_sum_policy

    lane_sum_policy.configure_sum_policy(False)

    if is_paravirtual_metal():
        # air64's stock BF16 prefix arithmetic differs by prefill span.
        # Keep cold upstream forwards, without APC or custom verify/cache kernels.
        logger.warning(
            "Apple Paravirtual Metal: generic-layer round driver without APC or speculation"
        )
        eng._prefix_invariant_dispatch = False
        eng._apc_prefill_stride = 0
        runner = BatchRunner(
            eng._model,
            eng._processor,
            executor=eng._executor,
            tokenizer=getattr(eng, "_tokenizer", None),
        )
        runner.clear_on_idle = bool(getattr(eng, "_mx_large_model", False))
        runner.stop_tokens = set(eng._get_eos_ids())
        runner.inflight = lambda: eng._active_count
        _configure_runner_memory(eng, runner, measure=True)
        from .round_driver.driver import RoundDriver
        from .round_driver.layer import build_layer

        # the model's own forward per row, no APC: the stock cold forwards, on the one driver
        runner.driver = RoundDriver(
            eng._model,
            layer=build_layer(eng._model, "generic"),
            stop_tokens=runner.stop_tokens,
            chunk=PREFILL_STEP,
            apc=None,
        )
        return runner

    spec_family = eng.is_spec_model_type(eng._config.get("model_type"))
    lm = eng._model.language_model
    hooks = eng._family_hooks()
    traits = registry.traits(eng._config.get("model_type"))
    own_forward = hooks.own_forward
    use_driver = spec_family and eng._round_driver_wanted(lm)
    # Every other model runs the generic layer: its own upstream forward per row, no drafter, no verify
    # kernels, no lane projections (the stock arithmetic is the contract there).
    generic_layer = not use_driver
    if generic_layer:
        if spec_family:
            logger.warning(
                "Speculative decoding is not available for %s on the round driver (no packed model "
                "layer for it yet); it decodes plain on the model's own forward",
                eng._config.get("model_type"),
            )
            from . import fallbacks

            fallbacks.record(
                "spec_unsupported",
                f"model_type {eng._config.get('model_type')!r}: spec family refused by the round "
                "driver; plain decode on the generic layer",
            )
        spec_family = False
    driver_lanes = 0
    if use_driver and not own_forward:
        # Row-invariant lane projections everywhere (before any verify
        # kernel install repacks them): every round-driver row uses them.
        from .blocks import linear as lane_linear

        lanes = lane_linear.convert(lm, skip=hooks.stock_layout_paths(lm))
        driver_lanes = lanes["converted"]
        if lm.args.tie_word_embeddings:
            lm._yunshu_lane_head = lane_linear.lane_head(lm.model.embed_tokens)
        logger.info(
            "Round driver: %d lane projections (%d skipped)",
            lanes["converted"],
            len(lanes["skipped"]),
        )
    drafter = None
    head = None  # dmtp: the MTP head beside the DFlash drafter
    draft_kind = "mtp"
    from . import spec_select
    from .mtp_checkpoint import (
        is_mtp_capable,
        mtp_head_problem,
        unindexed_mtp_warning,
    )

    warning = unindexed_mtp_warning(model_path)
    if warning:
        logger.warning(warning)
        fallbacks.record("mtp_head_unindexed", warning)
    choice = spec_select.choose(
        eng._config,
        spec_family=spec_family,
        mtp_capable=spec_family and is_mtp_capable(model_path),
        model_path=model_path,
        measure_path=model_path,
    )
    eng._spec_choice = choice
    external = choice.drafter
    if choice.kind != "none":
        logger.info("Speculative decoding: %s (%s)", choice.kind, choice.reason)
    elif own_forward or spec_family:
        problem = mtp_head_problem(model_path)
        note_drafting_off(choice, problem)
        logger.info(
            "Speculative decoding: off (drafting off: %s)",
            problem or choice.reason,
        )
    if external:
        # DFlash drafter directory, e.g. incoai/Qwen3.8-27B-DFlash2.
        from mlx_vlm.speculative.drafters import (
            load_drafter,
            validate_drafter_compatibility,
        )

        try:
            loaded_dir = spec_select.loader_drafter_dir(external, eng._config)
            drafter, draft_kind = load_drafter(loaded_dir)
            if spec_select.apply_declared_attention(drafter, loaded_dir):
                logger.info(
                    "DFlash drafter %s: causal draft blocks (as declared)", external
                )
            validate_drafter_compatibility(eng._model, drafter, draft_kind)
            if draft_kind == "dflash":
                drafter = hooks.adapt_dflash_drafter(drafter, loaded_dir)
        except Exception:
            if not choice.automatic:
                raise
            logger.warning(
                "DFlash drafter %s is not usable; falling back to MTP",
                external,
                exc_info=True,
            )
            fallbacks.record(
                "dflash_drafter_unusable", f"{external}: falling back to MTP"
            )
            drafter, draft_kind = None, "mtp"
        if draft_kind == "dflash":
            hooks.prepare_dflash_drafter(
                drafter, lm, int(settings.get("YUNSHU_DRAFT_BITS"))
            )
        if drafter is not None and choice.kind == "dmtp":
            # dmtp: the lane also carries the checkpoint's MTP head (its non-DFlash step)
            from mlx_vlm.speculative.drafters import validate_drafter_compatibility

            head = hooks.load_draft_head(eng._config, model_path)
            validate_drafter_compatibility(eng._model, head, "mtp")
    if drafter is None and choice.kind in ("mtp", "dflash"):
        # "dflash" here means the automatic drafter failed to load.
        from mlx_vlm.speculative.drafters import validate_drafter_compatibility

        if is_mtp_capable(model_path):
            drafter = hooks.load_draft_head(eng._config, model_path)
            validate_drafter_compatibility(eng._model, drafter, "mtp")
    block = settings.get("YUNSHU_MTP_BLOCK_SIZE")
    from . import serving_kernels

    kernels, block = serving_kernels.install(
        eng._model,
        eng._config,
        drafter=drafter,
        draft_kind=draft_kind,
        spec_family=spec_family,
        model_path=model_path,
        tokenizer=getattr(eng, "_tokenizer", None),
        block=block,
        driver_lanes=driver_lanes,
        hooks=hooks,
    )
    eng._split_prefill = bool(getattr(hooks, "split_label", None))
    hooks.release()
    eng._prefix_invariant_dispatch = bool(kernels and kernels.get("invariant"))
    # B-362: the status route reads this per loaded model (which fast paths it carries, in words).
    eng._serving_paths = serving_kernels.describe(kernels, block)
    # After the kernels: the identity names the prefill matmul they installed.
    eng._apc_prefill_stride = apc_prefill_stride(
        spec_family,
        bool((kernels or {}).get("invariant")),
        own_forward,
        _prefill_step(traits, PREFILL_STEP) if own_forward else PREFILL_STEP,
        generic=generic_layer,
    )
    # A layer that is not split-invariant keeps its APC checkpoints on the driver's atom grid (hit == cold, MS-045).
    eng._apc_atom_grid = None
    if generic_layer and eng._apc_prefill_stride and not eng._split_prefill:
        from .blocks.span import AtomGrid
        from .round_driver.driver import LONG_CHUNK

        # the generic layer's driver runs one atom size (chunk=PREFILL_STEP, no long grid), see build_batch_runner below
        eng._apc_atom_grid = AtomGrid(PREFILL_STEP, 1 << 60, LONG_CHUNK)
    # family-agnostic: restores any exact native KV/Arrays cache without the detached copy
    from .kernels import buffer_cache, cache_restore

    cache_restore.install()
    if spec_family and not own_forward:
        from .kernels import preempt

        preempt.install()
    cache_gib = settings.get("YUNSHU_PREFILL_BUFFER_CACHE_GB")
    if cache_gib is None:
        import mlx.core as _mx

        from .apc_manager import total_memory_bytes

        ceiling = settings.get("YUNSHU_MAX_MEMORY_GB")
        cache_gib = buffer_cache.auto_limit_gib_for_weights(
            total_memory_bytes(),
            _mx.get_active_memory(),
            int(float(ceiling) * (1 << 30)) if ceiling else None,
        )
    buffer_cache.install(float(cache_gib))
    budget = eng._apc_memory_gb()
    # cache off (budget 0) still builds a plan-only manager: a prompt's span plan must not depend on the cache
    plan_only = budget <= 0
    if eng._apc_backend is None and getattr(eng, "_apc_plan_manager", None) is None:
        # A rotating cache cannot be assembled from dense KV blocks, but
        # its native snapshot includes the window, absolute offset and
        # ring index. Upstream's grouped plan checks that every component
        # has a restore contract before admitting exact checkpoints.
        from mlx_vlm.apc import semantic_extra_hash

        from .apc_manager import YunshuAPCManager, prefix_cache_refusal

        refusal = prefix_cache_refusal(lm)
        eng._apc_refusal = refusal
        if refusal is not None:
            # a structural decision, not a degraded path: counted and logged, not a kernel fallback
            from . import engagement

            engagement.count("apc_not_admitted")
            logger.info(
                "prefix cache not admitted for %s: %s", eng._model_path, refusal
            )
        else:
            warm_mode = "off" if plan_only else str(settings.get("YUNSHU_APC_WARM"))
            share = float(settings.get("YUNSHU_APC_WARM_SHARE"))
            warm_gb = budget * share if warm_mode != "off" else 0.0
            boundary_tokens: list[int] = []
            assistant_header = None
            message_end = None
            if eng._apc_prefill_stride and eng._tokenizer is not None:
                # Generation guards end at these tags. A later cold chat
                # must finish the same prefix forward before assistant text.
                for marker in ("<think>", "</think>"):
                    ids = eng._tokenizer.encode(marker, add_special_tokens=False)
                    if len(ids) == 1:
                        boundary_tokens.append(int(ids[0]))
                start_ids = eng._tokenizer.encode(
                    "<|im_start|>", add_special_tokens=False
                )
                role_ids = eng._tokenizer.encode("assistant", add_special_tokens=False)
                end_ids = eng._tokenizer.encode("<|im_end|>", add_special_tokens=False)
                if len(start_ids) == len(role_ids) == len(end_ids) == 1:
                    assistant_header = (int(start_ids[0]), int(role_ids[0]))
                    message_end = int(end_ids[0])
            manager = YunshuAPCManager(
                num_blocks=512,
                block_size=16,
                disk=None if plan_only else eng._apc_disk_tier(),
                overrides={
                    "memory_max_gb": 0.01 if plan_only else budget - warm_gb,
                    **(
                        {"memory_reserve_gb": settings.get("YUNSHU_APC_RESERVE_GB")}
                        if settings.get("YUNSHU_APC_RESERVE_GB") is not None
                        else {}
                    ),
                },
                head_marker=eng._chatml_head_marker(),
                warm_mode=warm_mode,
                warm_bytes=int(warm_gb * (1 << 30)),
                prefill_stride=eng._apc_prefill_stride,
                prefill_alignment=eng._checked_prefill_alignment(),
                prefill_grid=eng._apc_atom_grid,
                prefill_boundary_tokens=tuple(boundary_tokens),
                prefill_assistant_header=assistant_header,
                prefill_message_end=message_end,
                persist_on_store=(
                    not plan_only and settings.get("YUNSHU_APC_PERSIST") == "store"
                ),
                persist_min_gain=PERSIST_MIN_GAIN_TOKENS,
                prefill_turn_boundary=(
                    settings.get("YUNSHU_NEXT_TURN_PREFILL") in ("boundary", "exact")
                ),
            )
            if eng._text_only:
                # text-only models reuse no prefix shorter than 32 tokens (exact_cache_min_tokens): a tiny shared
                # head (a warm-up's 21 tokens) would otherwise split a cold prompt's prefill and change its bits
                manager.exact_cache_min_tokens = max(manager.exact_cache_min_tokens, 32)
            if plan_only:
                eng._apc_plan_manager = manager
            else:
                eng._apc_backend = manager
                eng._install_apc_identity(lm)
                eng._apc_semantic_hash = semantic_extra_hash(
                    image_hash=0,
                    media={"audio": None, "video": None},
                    model=lm,
                    processor=eng._processor,
                )
    if drafter is not None and draft_kind == "dflash":
        if kernels is not None:
            hooks.configure_dflash_serving(lm, drafter, kernels)
            if head is not None:
                hooks.configure_mtp_lane(
                    lm, head, kernels, getattr(eng, "_tokenizer", None)
                )
    runner = BatchRunner(
        eng._model,
        eng._processor,
        apc_manager=eng._apc_backend,
        apc_semantic_hash=eng._apc_semantic_hash,
        drafter=drafter,
        draft_block_size=int(block) if block else None,
        apc_admit=eng._apc_capacity_allows,
        draft_kind=draft_kind,
        executor=eng._executor,
        head_drafter=head,
        tokenizer=getattr(eng, "_tokenizer", None),
    )
    runner.clear_on_idle = bool(getattr(eng, "_mx_large_model", False))
    runner.stop_tokens = set(eng._get_eos_ids())
    runner.inflight = lambda: eng._active_count
    tables = hooks.prepare_tables(eng._model)
    if tables:
        logger.info("Family lookup tables prepared at load: %d", tables)
    if drafter is not None:
        built = hooks.warm(eng._model)
        if built:
            logger.info("Family kernel plans built at load: %d", built)
    owner = _configure_runner_memory(
        eng,
        runner,
        measure=generic_layer,
        packed_chunk=(
            (_prefill_step(traits, 0) if own_forward else _round_prefill_chunk())
            if use_driver
            else None
        ),
    )
    # The RAM budget is sized once at load; re-probe the APC volume's room on the decode-step
    # pressure path so a disk that frees after load drops the stale no-SSD tier (engine-side).
    runner._apc_budget_recheck = None if plan_only else eng._recheck_apc_budget
    if (
        eng._apc_backend is not None
        and registry.apc_capacity(eng._config) is None
        and eng._derived_apc_capacity() is None
    ):
        from . import fallbacks

        text = eng._config.get("text_config") or {}
        fallbacks.record(
            "apc_capacity_unmeasured",
            f"{text.get('model_type') or eng._config.get('model_type')}: APC admits every prompt, "
            "no declared resident size and no measured cache cost (memory admission off or the probe measured nothing)",
        )
    apc = eng._apc_backend
    from . import vision_steps

    runner.probe_render = lambda images: eng._apply_vlm_template_with_cache(
        [
            {
                "role": "user",
                "content": [
                    part
                    for i, path in enumerate(images)
                    for part in (
                        {"type": "text", "text": f"Picture {i}."},
                        {"type": "image_url", "image_url": {"url": path}},
                    )
                ],
            }
        ],
        enable_thinking=False,
        max_images=len(images),
    )
    runner.probe_render_audio = lambda clips: eng._apply_vlm_template_with_cache(
        [
            {
                "role": "user",
                "content": [
                    part
                    for i in range(clips)
                    for part in (
                        {"type": "text", "text": f"Clip {i}."},
                        {"type": "input_audio", "input_audio": {"data": ""}},
                    )
                ],
            }
        ],
        enable_thinking=False,
        num_audios=clips,
    )
    cache_gb = settings.get("YUNSHU_VISION_CACHE_GB")
    images = vision_steps.tower_supported(eng._model)
    hears = getattr(eng, "_has_audio", False) is True
    if (cache_gb is None or cache_gb > 0) and (images or hears):
        from .apc_manager import total_memory_bytes
        from .feature_cache import FeatureStore, default_bytes

        config = eng._model.config
        width = (
            config.vision_config.out_hidden_size
            if images
            else getattr(getattr(config, "text_config", None), "hidden_size", 4096)
        )
        limit = (
            int(cache_gb * 2**30)
            if cache_gb is not None
            else default_bytes(width, total_memory_bytes())
        )
        store = FeatureStore(limit)
        runner.feature_store = store if images else None
        runner.audio_store = store if hears else None
        logger.info("Media feature cache: %.0f MiB", limit / 2**20)
        # given back first: a medium costs one tower pass to encode again
        runner.register_ledger_source(
            f"image_features:{owner}", store.nbytes, store.reclaim, order=0
        )
    if (
        runner.apc_manager is not None
        and getattr(eng, "_has_vision", False)
        and eng._processor is not None
    ):
        runner._media_scope()  # here, not in the first image request (logs what it found and how long it took)
    if (
        runner.apc_manager is not None
        and getattr(eng, "_has_audio", False) is True
        and eng._processor is not None
    ):
        runner._audio_scope()
        if runner.audio_store is not None:
            runner._audio_cache_scope()
    if apc is not None:
        runner.register_ledger_source(
            f"apc_ram:{owner}",
            apc.evictable_bytes,
            functools.partial(
                runner.reclaim_judged, functools.partial(reclaim_apc, apc)
            ),
            order=1,
            coming=getattr(apc, "coming_bytes", None),
        )
        apc.share = runner.ledger.caches.join(
            f"apc_ram:{owner}", apc, runner.interactive_work
        )
    if (
        runner.memory_gate is not None
        and runner.memory_gate.workspace is not None
        and apc is not None
    ):
        gate = runner.memory_gate
        # APC RAM entries are evictable before a prefill, so admission counts them as free room;
        # and (unless the user fixed it) a store keeps what the next turn of that conversation needs.
        gate.apc_resident = apc.evictable_bytes
        if settings.get("YUNSHU_APC_RESERVE_GB") is None and hasattr(
            apc, "reserve_policy"
        ):
            apc.reserve_policy = gate.apc_reserve_bytes
    # Ragged decode attention for the speculative lane (the dense-lane route
    # of every model with qwen3_5 attention; lossless; measured 2026-09-29).
    # KV precision is the user's memory/quality choice.
    precision = eng._kv_format
    from .blocks import kv as ragged_kv

    if (
        use_driver
        and not own_forward
        and precision in ("bf16", "int8")
        and ragged_kv.install(eng._model.language_model)
        and ragged_kv.supports(eng._model.language_model)
    ):
        runner.ragged_kv = precision
        logger.info("KV precision: %s (decode rows of the packed attention)", precision)
    elif precision != "bf16" and not generic_layer:
        # a setting the packed layer cannot honour fails the load, naming it (never a quiet bf16 KV)
        raise RuntimeError(
            f"YUNSHU_KV_PRECISION={precision} is not available for this model on the round driver "
            "(its attention is not Qwen3.5-family: Flash-Next keeps a bf16 KV); unset it"
        )
    row_mode = None  # the generic layer's row drafter, for the engaged log line
    if generic_layer:
        from .arch import registry as arch_registry
        from .round_driver.composed import ComposedLayer
        from .round_driver.driver import RoundDriver
        from .round_driver.layer import language_model

        lm_generic = language_model(eng._model)
        row_drafters = eng._generic_row_drafters(model_path)
        row_mode = generic_draft_mode(
            row_drafters, bool(settings.get("YUNSHU_NGRAM_DEFAULT"))
        )
        # text checkpoints only: the dense layer was measured on mlx-lm text models, not on VLM towers
        # the dense layer's slot buffers carry bf16 / int8 KV; auto and 2-4 bit KV quantization run on the
        # generic layer (kernels/quant_kv.py)
        quant_kv = eng._kv_format in (
            "auto",
            "q2",
            "q3",
            "q4",
        )
        from .round_driver import dense as dense_layer

        # a vision-language checkpoint's text stack decodes on the dense layer when its rope is the plain offset rotary (no multimodal
        # positions): the prefill (images included) is the generic layer's either way
        vlm_refusal = (
            None if eng._text_only else dense_layer.vlm_text_stack_refusal(lm_generic)
        )
        dense_ok = (
            (eng._text_only or vlm_refusal is None)
            and not quant_kv
            and arch_registry.adapter("dense").probe(lm_generic)
        )
        adapter = arch_registry.adapter("dense" if dense_ok else "generic")
        kv_format = eng._kv_format if eng._text_only else precision
        if kv_format == "int8" and not adapter.caps.kv_int8:
            raise RuntimeError(
                "int8 KV cache (YUNSHU_KV_PRECISION / kv_precision) is "
                f"not available for this model on the round driver ({adapter.name} layer); unset it"
            )
        if adapter.name == "dense":
            logger.info("Dense layer: engaged")
        else:
            from . import fallbacks

            reason = (
                "KV quantization (auto / 2-4 bit) runs on the generic layer"
                if quant_kv
                else f"vision-language checkpoint: {vlm_refusal}"
                if vlm_refusal is not None
                else dense_layer.why_not(lm_generic) or "unsupported"
            )
            logger.info("Dense layer: not applicable (generic layer): %s", reason)
            fallbacks.record("dense_layer_unsupported", reason)
        runner.driver = RoundDriver(
            eng._model,
            layer=ComposedLayer(
                adapter,
                lm_generic,
                model_type=eng._config.get("model_type"),
                prefill_only_room=runner.memory_gate.prefill_room
                if runner.memory_gate
                else None,
            ),
            kv_format=kv_format,
            plan=eng._key_plan(),
            stop_tokens=runner.stop_tokens,
            chunk=PREFILL_STEP,
            apc=eng._apc_backend,
            row_drafters=row_drafters,
        )
        runner.layer_blocks = _declare_layer_blocks(eng, runner.driver.layer)
    if use_driver:
        from .round_driver.driver import RoundDriver
        from .round_driver.layer import build_layer

        runner.driver = RoundDriver(
            eng._model,
            layer=build_layer(eng._model),
            plan=eng._key_plan(),
            drafter=drafter if draft_kind == "mtp" else head,
            dflash_drafter=drafter if draft_kind == "dflash" else None,
            plain_verify=drafter is None,
            stop_tokens=runner.stop_tokens,
            # a non-split-invariant family prefills on the grid the APC checkpoints sit on
            # (apc_prefill_stride), so a hit runs the spans a cold prompt did
            chunk=_prefill_step(traits, 0)
            if own_forward
            else (traits.prefill_chunk or _round_prefill_chunk()),
            fixed_atoms=bool(traits.prefill_chunk) and not own_forward,
            apc=eng._apc_backend,
            apc_plan=getattr(eng, "_apc_plan_manager", None),
            kv_format=hooks.kv_format or precision,
            max_draft=_max_draft(traits, block) if own_forward else None,
        )
        runner.layer_blocks = _declare_layer_blocks(eng, runner.driver.layer)
        if draft_kind == "dflash":
            # drafter windows are kept per target checkpoint (window_store.target_salt)
            runner.driver.lm._yunshu_window_target = eng._apc_disk_namespace()
    # SPEC-46 L115 (upstream splash 38cb725a): compile the vision tower's kernels at load time so
    # the first image pays no pipeline-creation stall (the stepped path, SPEC-34, slices the
    # tower's WORK; this removes its COMPILATION). A failed warm is a log line, never a load
    # breaker — the tower still works, the first image just pays once.
    try:
        from . import vision_steps

        if vision_steps.warm(eng._model, eng._processor):
            logger.info(
                "vision tower warmed: kernels compiled at load (first image pays no stall)"
            )
    except Exception:  # noqa: BLE001
        logger.warning("vision tower warm skipped", exc_info=True)
    logger.info(
        "Batch runner: apc=%s draft=%s block=%s verify_kernels=%s kv=%s",
        f"{eng._apc_backend.memory_max_bytes / 2**30:.1f}GiB"
        if eng._apc_backend is not None
        else "off",
        draft_kind if drafter is not None else (row_mode or "off"),
        block or "default",
        kernels,
        precision if use_driver else "bf16",
    )
    logger.info("Round driver layer: %s", "generic" if generic_layer else "packed")
    return runner
