"""Flash-Next (Qwen4) install hooks: every load-time patch, sanitize and head load the VLM engine used to branch on."""

from __future__ import annotations

import logging

from ... import settings
from ..manifest import LoadHooks
from ..qwen35.spec_install import SpecInstall

logger = logging.getLogger(__name__)

# Split prefill on Flash-Next: stock quantized projections / expert gather (the fixed-tile NAX variants lost on cold TTFT and
# were deleted) with the step GDN kernel and 64-aligned checkpoints. Not bit-split-invariant; the gate is the quality verdict.


class Qwen4Hooks(SpecInstall, LoadHooks):
    own_forward = True
    row_exact_verify = True
    kv_format = "bf16"
    max_ops_per_buffer = 200

    def __init__(self) -> None:
        self._ple_scales: dict = {}
        self._mtp_weights: dict | None = None
        self._direct_norms = False
        self._config: dict | None = None

    def before_load(self, config: dict) -> None:
        # Only the op cap is raised (``max_ops_per_buffer``, applied by the engine with the user's setting
        # first). A raised per-buffer MB cap gave no decode gain on MLX main and made a 48-layer prompt span hold
        # 20-25 GiB of command-buffer temporaries (main reads the cap per commit); the stock 50 MB keeps the
        # prefill workspace at the 0.32.4 level.
        from yunshu_engine.arch.qwen4.config_gate import normalize_config

        normalize_config(config)
        self._config = config

    def loader_config(self, config: dict) -> dict:
        """mlx-vlm picks the model package, and its vision tower checks the vision type, by ``model_type`` name; it ships none for
        ``qwen4_moe`` (the official release, the ``qwen4_exp`` architecture). The copy handed to mlx-vlm names the implementing
        package at the top and in the text / vision sub-configs; the checkpoint's own config and every family gate keep their names."""
        from yunshu_engine.arch.qwen4 import family

        def renamed(cfg: dict, suffix: str = "") -> dict:
            name = cfg.get("model_type")
            if not isinstance(name, str) or not name.endswith(suffix):
                return cfg
            base = name[: len(name) - len(suffix)] if suffix else name
            module = family.module_of_type(base)
            return cfg if module == base else {**cfg, "model_type": module + suffix}

        out = renamed(config)
        for key, suffix in (("text_config", "_text"), ("vision_config", "_vision")):
            sub = config.get(key)
            new = renamed(sub, suffix) if isinstance(sub, dict) else sub
            if new is not sub:
                if out is config:
                    out = dict(config)
                out[key] = new
        return out

    def prepare_dflash_drafter(self, drafter, lm, bits: int) -> None:
        """The shared DFlash drafter preparation, plus how this family's drafter reads the target's hidden states (family.DRAFT_HIDDEN_REDUCTION)
        for every capture site of the Flash-Next forward."""
        from yunshu_engine.arch.qwen4 import family

        super().prepare_dflash_drafter(drafter, lm, bits)
        lm.model._yunshu_draft_reduction = family.draft_hidden_reduction(self._config)
        logger.info("DFlash target hidden: %s", lm.model._yunshu_draft_reduction)

    def tokenizer_dir(self, model_path, *, config: dict | None = None):
        """The release ships its tokenizer and processor as remote code (tiktoken, a Python chat encoder); the stock loaders get a
        directory with a plain fast tokenizer and the processor settings instead (tokenizer_compat.ensure_frontend_dir). The preview
        checkpoints are read as they are, except that one without tokenizer.json gets a tokenizer built from tiktoken.model."""
        from pathlib import Path

        from yunshu_engine.arch.qwen4 import family, tokenizer_compat

        path = Path(model_path)
        config = config if config is not None else self._config or {}
        model_type = config.get("model_type")
        if (
            isinstance(model_type, str)
            and family.module_of_type(model_type) != model_type
        ):
            return tokenizer_compat.ensure_frontend_dir(
                path, self.loader_config(config)
            )
        if (path / "tokenizer.json").is_file() or not (
            path / "tiktoken.model"
        ).is_file():
            return model_path
        return tokenizer_compat.ensure_tokenizer_dir(path)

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
        installed = {}
        from yunshu_engine.arch.qwen4.kernels import hc_prefill

        installed["hc_prefill"] = hc_prefill.install()
        # the served block itself: the raw model layer loop's self.mlp(mixed) takes the fused
        # counting-sort + grouped-GEMM MoE prefill when admitted (Rapid-MLX parity), else stock
        from yunshu_engine.arch.qwen4.kernels import qwen4_moe_prefill

        installed["moe_prefill"] = qwen4_moe_prefill.install()
        if settings.get_bool("YUNSHU_QSA_SPARSE_PREFILL"):
            from yunshu_engine.arch.qwen4.kernels import qsa_sparse_prefill

            installed["qsa_sparse_prefill"] = qsa_sparse_prefill.install()
        from yunshu_engine.arch.qwen4.kernels import qsa_decode_strided

        # explicit replacements of two upstream QSA functions: raise if upstream changed (vendor.json pins them)
        qsa_decode_strided.install()

        from yunshu_engine.arch.qwen4.kernels import qsa_index_capacity

        qsa_index_capacity.install()

        # kernels/lane_virtual.py (REF-GUARD-ARCH): the Qwen4 language-module provider for install_qwen4
        from yunshu_engine.arch.qwen4.family import qwen4_first_module
        from yunshu_engine.arch.qwen4.kernels import tf_hc_forward
        from yunshu_engine.blocks.gdn_window import register_cache_replay
        from yunshu_engine.kernels import lane_virtual

        register_cache_replay(tf_hc_forward._point_gated_delta)
        lane_virtual.register_qwen4_first_module(qwen4_first_module)
        for kind, ok in installed.items():
            if not ok:  # mlx-vlm has no Qwen4 module this kernel can patch
                fallbacks.record(f"qwen4_install_{kind}", "install() returned False")

    def configure_serving(self, lm, drafter, block):
        from yunshu_engine.blocks.gdn_window import GDNWindowRecurrence

        from .bindings import prepare
        from .kernels import qwen4_attn_epilogue, tf_hc_forward

        verifier, parent = prepare(lm)
        tf_hc_forward.install(verifier)
        qwen4_attn_epilogue.install(verifier)
        GDNWindowRecurrence.install_cache_replay(verifier)
        from yunshu_engine.arch.qwen4.mtp import configure_lane

        kernels, block = configure_lane(lm, drafter, block)
        if drafter is not None:
            # the MTP head is built of the target's classes: what the target got per instance it gets too
            self._install_blocks(drafter)
        # the omlx_q4 fused GDN decode / prefill / batch-decode plans (verify helpers are used by qwen4_gdn already)
        from yunshu_engine.kernels.omlx_q4 import gdn_prework as _q4

        kernels["gdn_q4_prework"] = bool(_q4.apply_qwen35_gdn_prework_patch(lm, parent))
        return kernels, block

    def install_split_prefill(self, lm) -> str | None:
        """Split prefill for a Flash-Next target (the engine calls it after ``configure_serving``): the NAX prefill
        loader, the GDN with the Qwen3.5 GatedDeltaNet split hooks, and 64-aligned checkpoints. The projections and
        the expert gather run MLX's stock quantized matmul, which picks its kernel by row count, so Flash-Next
        prefill is no longer bit-identical across cuts. The kernel id ``split64-fn-stockmm`` keeps caches written
        under the old fixed-tile arithmetic from restoring. None (stock prefill) when the device or build has no
        NAX."""
        from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet

        from yunshu_engine.blocks.gdn_window import GDNWindowRecurrence
        from yunshu_engine.kernels import gdn_prefill, nax_prefill

        if not nax_prefill.enable():
            from yunshu_engine import engagement, fallbacks

            fallbacks.record(
                "qwen4_split_prefill_refused",
                "NAX prefill device/ABI qualification unavailable",
                expected=True,
            )
            engagement.count("qwen4_split_prefill_refused")
            return None
        # YUNSHU_PREFILL_GDN picks the recurrence as on the 27B: step (default, the per-token fp32 kernel) or chunked
        # (MLX's gated_delta_update, identity-padded to 64; its g/beta are fp32 on the pinned MLX main build)
        chunked = {"step": False, "chunked": True}.get(
            settings.get("YUNSHU_PREFILL_GDN")
        )
        if chunked is None:
            from yunshu_engine import engagement, fallbacks

            fallbacks.record(
                "qwen4_split_prefill_refused",
                f"prefill_gdn={settings.get('YUNSHU_PREFILL_GDN')!r}, requires step or chunked",
            )
            engagement.count("qwen4_split_prefill_refused")
            return None
        GDNWindowRecurrence.install(chunked=chunked, family=self.family, model=lm)
        gdn_prefill.install_split_hooks(lm, Qwen3_5GatedDeltaNet)
        logger.info(
            "Flash-Next split prefill: stock quantized matmul, step GDN, alignment=64"
        )
        return "split64-fn-stockmm"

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

    @staticmethod
    def _install_blocks(model) -> None:
        """The norm, selection and prologue kernels on ``model``'s own modules (a target or its MTP head)."""
        from yunshu_engine.arch.qwen4.kernels import (
            fused_rms_norm,
            qsa_fused_select,
            qwen4_attn_prologue,
        )

        qsa_fused_select.install(model)
        qwen4_attn_prologue.install(model)
        fused_rms_norm.install(model)

    def after_load(self, model) -> None:
        from yunshu_engine.arch.qwen4 import ple_parallel

        ple_parallel.install_model(
            model.language_model, getattr(self, "_ple_read_threads", 0)
        )
        self._install_blocks(model)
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
        from yunshu_engine.arch.qwen4 import flashnext
        from yunshu_engine.arch.qwen4.kernels import (
            hc_prefill,
            qwen4_gdn,
            tf_hc_forward,
        )

        hc_prefill.forget(model)
        tf_hc_forward.forget(model)
        qwen4_gdn.forget(model)
        flashnext.forget_segments(model)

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

    def workspace_per_context_cap(self) -> tuple[int, int] | None:
        # The QSA indexer scores a chunk's rows in tiles of at most 256 MiB of fp32 scores (kernels/qsa_fused_select.py), so from about 64K
        # context tokens (where the first tile split happens) the prefill workspace stops growing at the short-context rate the admission probe
        # fits (19-24 KB per context token): measured beyond-KV peak of one cold prompt, checkpoint stores off, 2.23 / 2.72 / 3.45 GiB at 33K /
        # 131K / 262K tokens = 5.6 KB per context token above 33K (docs/research/qwen4/prefill_peak_off3.json). 8 KB keeps margin. The bound
        # starts at 131072 because the memory ladder's 113K rung (copy path, flush in the estimate) measured 11.24 GiB against an estimate of
        # 9.72 with the bound applied from the first token (run 20261205-041009-56922c72-q4post-mem).
        return (8192, 131072)

    def prepare_tables(self, model) -> int:
        # the resident PLE table becomes a few stacked tables, so its lookup needs no host sync mid-build
        from yunshu_engine.arch.qwen4 import ple_device

        return ple_device.stack_model(model.language_model)

    def release(self) -> None:
        self._mtp_weights = None

    def ple_from_files(self, config: dict, model_path) -> bool:
        from yunshu_engine.arch.qwen4.ple_ssd import external_ple

        return external_ple(config, model_path)

    def is_external_tensor(self, key: str) -> bool:
        from yunshu_engine.arch.qwen4.ple_ssd import is_ple_tensor

        return is_ple_tensor(key)

    def install_parallel_reads(self, threads: int) -> None:
        self._ple_read_threads = threads

    def external_bytes_read(self, model_path) -> int:
        from yunshu_engine.arch.qwen4.ple_ssd import bytes_read_from_files

        return bytes_read_from_files(model_path)
