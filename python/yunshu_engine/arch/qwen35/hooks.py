"""Qwen3.5 install hooks: the family's side of split-invariant prefill."""

from __future__ import annotations

import logging

from ... import settings
from ..manifest import LoadHooks
from .spec_install import SpecInstall

logger = logging.getLogger(__name__)


def _is_qwen35_attention(cls: type) -> bool:
    return cls.__name__ == "Qwen3_5Attention" and cls.__module__.startswith(
        "mlx_vlm.models.qwen3_5"
    )


class Qwen35Hooks(SpecInstall, LoadHooks):
    yarn: dict | None = None  # what extend_context declared (None: native rope)

    def extend_context(self, config: dict, factor: float) -> dict | None:
        from yunshu_engine.arch.qwen35 import yarn

        info = yarn.extend_config(config, factor)
        if info is not None:
            self.yarn = info
        return info

    def after_load(self, model) -> None:
        if self.yarn is not None:
            from yunshu_engine.arch.qwen35 import yarn

            yarn.check_loaded(model, self.yarn)

    def fingerprint_extra(self) -> dict:
        factor = float(settings.get("YUNSHU_YARN_FACTOR"))
        return {} if factor == 1 else {"yarn_factor": factor}

    def exact_speculative_verifier(self, lm=None) -> object:
        from yunshu_engine.kernels.model_bindings import prepare

        if lm is None:
            from mlx_vlm.models.qwen3_5.speculative_verifier import (
                Qwen3_5BatchInvariantForward,
            )

            return Qwen3_5BatchInvariantForward()
        return prepare(lm)

    def wants_round_driver(self, lm) -> bool:
        """A dense / MoE Qwen3.5-family decoder, when the lane arithmetic is ready (an unquantized checkpoint needs
        no self-test: the lane matmul reads quantized weights only)."""
        import mlx.nn as nn

        from yunshu_engine.arch.qwen35 import forward
        from yunshu_engine.kernels.tensorfold.lane_qmm import ready

        reason = forward.unsupported_reason(lm)
        if reason is not None:
            from yunshu_engine import engagement, fallbacks

            fallbacks.record("qwen35_packed_structure", reason)
            engagement.count("qwen35_packed_structure_refused")
            return False
        from yunshu_engine.blocks.kv import non_bf16_attention

        wrong = non_bf16_attention(lm)
        if wrong is not None:
            # the packed forward's attention (tile / ragged kernels) reads bf16 and has no other-dtype variant
            from yunshu_engine import engagement, fallbacks

            fallbacks.record(
                "packed_layer_dtype",
                f"packed layer off: attention computes in {wrong}, the Qwen3.5 kernels take bf16 (serving on the generic layer)",
            )
            engagement.count("packed_layer_dtype_refused")
            logger.info("Round driver: packed layer needs bf16 attention (%s)", wrong)
            return False
        quantized = any(
            isinstance(m, nn.QuantizedLinear) for _, m in lm.named_modules()
        )
        if quantized and not ready():
            from yunshu_engine import engagement, fallbacks

            fallbacks.record(
                "lane_selftest_failed",
                "packed layer off: the lane arithmetic self-test failed (serving on the generic layer: other arithmetic, no speculation)",
            )
            engagement.count("lane_selftest_refused")
            logger.warning(
                "Round driver: lane arithmetic self-test failed; serving on the generic layer"
            )
            return False
        return True

    def install_kernels(self) -> None:
        super().install_kernels()
        # kernels/int8_tile.py (REF-GUARD-ARCH): the tree_verify provider the int8 tile kernels read
        from yunshu_engine.arch.qwen35 import tree_verify
        from yunshu_engine.kernels import int8_tile

        int8_tile.register_tree_verify(tree_verify)
        # blocks/kv.py (REF-GUARD-ARCH): the gated attention class the ragged KV block patches
        from yunshu_engine.blocks import kv as ragged_kv

        ragged_kv.register_attention_patcher(
            _is_qwen35_attention,
            ragged_kv.patch_qwen35_attention,
            ragged_kv.patch_qwen35_verify,
        )
        # blocks/mlp.py (REF-GUARD-ARCH): one launch pair for router, experts and shared expert of a decode / verify step
        from yunshu_engine.blocks import mlp as shared_mlp

        from . import routed_rows

        shared_mlp.register_routed_rows(routed_rows.step)

    def stock_layout_paths(self, lm) -> tuple[str, ...]:
        from . import routed_rows

        return routed_rows.stock_layout_paths(lm)

    def configure_mtp_lane(self, lm, drafter, kernels: dict, tokenizer) -> None:
        """Copy-row budget for the driver's MTP verify."""
        from yunshu_engine.arch.qwen35 import mtp_lane

        kernels["copy_rows"] = mtp_lane.set_copy_rows(
            settings.get("YUNSHU_SPEC_COPY_ROWS"),
            mtp_lane.verify_max_rows(bool(kernels.get("lane_linear")), lm),
        )

    def install_split_prefill(self, lm) -> str | None:
        """Keep the last prompt row on the ordinary prefill forward and convolution."""
        from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet

        from yunshu_engine.kernels.gdn_prefill import install_split_hooks

        install_split_hooks(lm, Qwen3_5GatedDeltaNet)
        from yunshu_engine.arch.qwen35 import attn_split

        # the gated attention owns its split-prefill body
        attn_split.install(lm, _is_qwen35_attention)
        return "split64-v1"

    def ane_ffn_targets(self) -> tuple[type, ...]:
        """The dense Qwen3.5 MLP class the Neural Engine FFN split patches (mlx-vlm without it: none)."""
        # Patches upstream mlx-vlm 0.7.8 mlx_vlm.models.qwen3_5.language.Qwen3_5MLP.__call__ (vendor.json kind=patches)
        try:
            from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP
        except ImportError:
            return ()
        return (Qwen3_5MLP,)
