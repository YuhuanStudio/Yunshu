"""Flash-Next (Qwen4) install hooks: every load-time patch, sanitize and head load the VLM engine used to branch on."""

from __future__ import annotations

import logging

from ... import settings
from ..manifest import LoadHooks
from ..qwen35.spec_install import SpecInstall

logger = logging.getLogger(__name__)

# The split-invariant prefill chain (chunked GDN, fixed-tile NAX projections) stays off on Flash-Next until its chunked
# recurrence is within the fp32-reference KLD of the stock step kernel (kld_ref must equal base). The one switch point.


class Qwen4Hooks(SpecInstall, LoadHooks):
    own_forward = True
    row_exact_verify = True
    kv_format = "bf16"
    max_ops_per_buffer = 200

    def __init__(self) -> None:
        self._ple_scales: dict = {}
        self._mtp_weights: dict | None = None
        self._direct_norms = False

    def before_load(self, config: dict) -> None:
        # Only the op cap is raised (``max_ops_per_buffer``, applied by the engine with the user's setting
        # first). A raised per-buffer MB cap gave no decode gain on MLX main and made a 48-layer prompt span hold
        # 20-25 GiB of command-buffer temporaries (main reads the cap per commit); the stock 50 MB keeps the
        # prefill workspace at the 0.32.4 level.
        from yunshu_engine.arch.qwen4.config_gate import normalize_config

        normalize_config(config)

    def check_weights(self, config: dict, weights: dict) -> None:
        from yunshu_engine.arch.qwen4.config_gate import check_ple_weights

        check_ple_weights(config, weights)

    def collect_weights(self, weights: dict, external_ple: bool) -> dict:
        from yunshu_engine.arch.qwen4.ple_scale import collect_table_scales

        self._ple_scales = collect_table_scales(weights)
        if external_ple:
            # the per-table scales are applied by after_load; left in place without their shards,
            # upstream's FP8 conversion would take them for an FP8 PLE pack (upstream drops them
            # anyway when the shards are loaded)
            from yunshu_engine.arch.qwen4.ple_ssd import is_ple_scale

            weights = {k: v for k, v in weights.items() if not is_ple_scale(k)}
        return weights

    def draft_full_readout(self, lm):
        """Full-vocabulary argmax of a head's mixed state ``[R, D]`` (the reduced draft vocabulary's fallback)."""
        import mlx.core as mx

        from yunshu_engine.arch.qwen4.flashnext import head_logits

        def readout(mixed):
            return mx.argmax(head_logits(lm, mixed), axis=-1)

        return readout

    def register_gdn_flavor(self) -> None:
        """The shared GDN kernels patch Flash-Next classes only after this ran (logged: engagement evidence)."""
        from yunshu_engine.arch.qwen4 import family
        from yunshu_engine.kernels import gdn_flavor

        family.register_gdn_flavor()
        logger.info(
            "Qwen4 GDN flavor registered for the shared kernels (%s)",
            gdn_flavor.gdn_class_name("qwen4"),
        )

    def install_kernels(self) -> None:
        super().install_kernels()
        self.register_gdn_flavor()
        from yunshu_engine.arch.qwen4.kernels import tf_hc_forward

        # blocks/mlp.py reaches the fused router + experts through this provider (REF-GUARD-ARCH)
        from yunshu_engine.blocks.mlp import register_fused_moe

        from ... import fallbacks

        register_fused_moe(tf_hc_forward._moe)
        installed = {"fused_hc": tf_hc_forward.install()}
        if settings.get_bool("YUNSHU_QSA_SPARSE_PREFILL"):
            from yunshu_engine.arch.qwen4.kernels import qsa_sparse_prefill

            installed["qsa_sparse_prefill"] = qsa_sparse_prefill.install()
        from yunshu_engine.arch.qwen4.kernels import (
            qsa_decode_strided,
            qsa_fused_select,
        )

        # explicit replacements of two upstream QSA functions: raise if upstream changed (vendor.json pins them)
        qsa_decode_strided.install()
        qsa_fused_select.install()
        from yunshu_engine.arch.qwen4.kernels import qwen4_attn_prologue

        qwen4_attn_prologue.install()
        from yunshu_engine.arch.qwen4.kernels import qwen4_attn_epilogue

        qwen4_attn_epilogue.install()
        from yunshu_engine.arch.qwen4.kernels import tf_hc_forward
        from yunshu_engine.blocks.gdn_window import (
            GDNWindowRecurrence,
            register_cache_replay,
        )

        register_cache_replay(tf_hc_forward._point_gated_delta)
        installed["qwen4_gdn"] = GDNWindowRecurrence.install_cache_replay()
        # kernels/lane_virtual.py (REF-GUARD-ARCH): the Qwen4 language-module provider for install_qwen4
        from yunshu_engine.arch.qwen4.family import qwen4_first_module
        from yunshu_engine.kernels import lane_virtual

        lane_virtual.register_qwen4_first_module(qwen4_first_module)
        for kind, ok in installed.items():
            if not ok:  # mlx-vlm has no Qwen4 module this kernel can patch
                fallbacks.record(f"qwen4_install_{kind}", "install() returned False")

    def configure_serving(self, lm, drafter, block):
        from yunshu_engine.arch.qwen4.mtp import configure_lane

        kernels, block = configure_lane(lm, drafter, block)
        # the omlx_q4 fused GDN decode / prefill / batch-decode plans (verify helpers are used by qwen4_gdn already)
        from yunshu_engine.kernels.omlx_q4 import gdn_prework as _q4

        kernels["gdn_q4_prework"] = bool(_q4.apply_qwen35_gdn_prework_patch())
        return kernels, block

    def install_split_prefill(self, lm) -> str | None:
        """Split-invariant prefill for a Flash-Next target (the engine calls it after ``configure_serving``): the NAX
        prefill kernels, the step-kernel GDN with the Qwen3.5 GatedDeltaNet split hooks, the fixed-tile NAX matmul on
        the raw-layout projections (``kernels.nax_raw``), the fixed-tile expert gather and the 2048-row router, with
        64-aligned checkpoints: a cold run and a cache hit are the same arithmetic at every cut (P-1 fix A/B).
        None (stock prefill) when the device or build has no NAX."""
        from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet

        from yunshu_engine.blocks.gdn_window import GDNWindowRecurrence
        from yunshu_engine.kernels import gdn_prefill, nax_prefill

        if not nax_prefill.enable():
            return None
        # YUNSHU_PREFILL_GDN picks the recurrence as on the 27B: step (default, the per-token fp32 kernel) or chunked
        # (MLX's gated_delta_update, identity-padded to 64; its g/beta are fp32 on the pinned MLX main build)
        chunked = {"step": False, "chunked": True}.get(
            settings.get("YUNSHU_PREFILL_GDN")
        )
        if chunked is None:
            return None
        GDNWindowRecurrence.install(chunked=chunked, family=self.family)
        gdn_prefill.install_split_hooks(lm, Qwen3_5GatedDeltaNet)
        from yunshu_engine.kernels import nax_raw

        swapped = nax_raw.install(
            item for layer in lm.model.layers for item in layer.named_modules()
        )
        from yunshu_engine.kernels import nax_gather

        gathered = nax_gather.install(
            item for layer in lm.model.layers for item in layer.named_modules()
        )
        logger.info(
            "Flash-Next split prefill: fixed-tile NAX matmul on %d projections, %d expert banks, chunked GDN, alignment=64",
            swapped["nax_raw"],
            gathered["nax_gather"],
        )
        return "split64-fn-v1"

    def prepare_weights(self, model, weights: dict, prepare) -> dict:
        from yunshu_engine.arch.formats.model_patches import sanitize_qwen4_checkpoint
        from yunshu_engine.arch.qwen4.norms import infer_direct_gamma, normalize

        weights, self._mtp_weights = sanitize_qwen4_checkpoint(
            model, weights, prepare=prepare
        )
        self._direct_norms = infer_direct_gamma(weights)
        logger.info(
            "Qwen4 norms: %s convention",
            "direct-gamma" if self._direct_norms else "offset (1 + w)",
        )
        normalize(model, weights, direct=self._direct_norms)
        return weights

    def after_load(self, model) -> None:
        if not self._ple_scales:
            return
        from yunshu_engine.arch.qwen4.ple_scale import apply_table_scales

        n_scaled = apply_table_scales(model.language_model, self._ple_scales)
        if n_scaled:
            logger.info(
                "Qwen4 PLE: %d n-gram table(s) scaled by %s",
                n_scaled,
                sorted(set(self._ple_scales.values())),
            )

    def forget(self, model) -> None:
        from yunshu_engine.arch.qwen4.kernels import tf_hc_forward

        tf_hc_forward.forget(model)

    def fingerprint_extra(self) -> dict:
        return {"qwen4_norms": "direct-gamma-v1"} if self._direct_norms else {}

    def wants_round_driver(self, lm) -> bool:
        from yunshu_engine.arch.qwen4 import flashnext

        return flashnext.is_flash_next(lm)

    def load_draft_head(self, config: dict, model_path):
        from yunshu_engine.arch.qwen4.mtp import load_native_head

        head = load_native_head(
            config, self._mtp_weights, direct_norms=self._direct_norms
        )
        self._mtp_weights = None
        return head

    def warm(self, model) -> int:
        # the GDN verify plans (stacked projection rows, about 2 GiB on the 27B-class Flash-Next checkpoint) are
        # built on the first speculative window; at load they are part of the baseline, not growth after it
        import mlx.core as mx

        from .kernels import qwen4_gdn

        built = 0
        for _, module in model.language_model.named_modules():
            plan = qwen4_gdn.plan_for(module)
            if plan is not None:
                mx.eval(plan)
                built += 1
        return built

    def release(self) -> None:
        self._mtp_weights = None

    def ple_from_files(self, config: dict, model_path) -> bool:
        from yunshu_engine.arch.qwen4.ple_ssd import external_ple

        return external_ple(config, model_path)

    def is_external_tensor(self, key: str) -> bool:
        from yunshu_engine.arch.qwen4.ple_ssd import is_ple_tensor

        return is_ple_tensor(key)

    def install_parallel_reads(self, threads: int) -> None:
        from yunshu_engine.arch.qwen4 import ple_parallel

        ple_parallel.install(threads)

    def external_bytes_read(self, model_path) -> int:
        from yunshu_engine.arch.qwen4.ple_ssd import bytes_read_from_files

        return bytes_read_from_files(model_path)
