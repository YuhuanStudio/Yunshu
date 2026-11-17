"""Qwen3.5 install hooks: the family's side of split-invariant prefill."""

from __future__ import annotations

from ..manifest import LoadHooks


class Qwen35Hooks(LoadHooks):
    def exact_speculative_verifier(self) -> object:
        from mlx_vlm.models.qwen3_5 import language as q35

        return q35._EXACT_SPECULATIVE_VERIFIER

    def install_kernels(self) -> None:
        super().install_kernels()
        # kernels/int8_tile.py (REF-GUARD-ARCH): the tree_verify provider the int8 tile kernels read
        from yunshu_engine.arch.qwen35 import tree_verify
        from yunshu_engine.kernels import int8_tile

        int8_tile.register_tree_verify(tree_verify)

    def install_split_prefill(self, lm) -> str | None:
        """Keep the last prompt row on the ordinary prefill forward and convolution."""
        from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet

        from yunshu_engine.kernels.gdn_prefill import (
            in_prefill_math,
            install_fused_conv,
            install_norm_scale,
            split_enabled,
        )

        supports = getattr(lm, "_supports_batch_invariant_decode", None)
        if not getattr(supports, "_yunshu_split_prefill", False):

            def supported():
                return not (split_enabled() and in_prefill_math()) and (
                    supports() if callable(supports) else True
                )

            supported._yunshu_split_prefill = True  # type: ignore[attr-defined]
            lm._supports_batch_invariant_decode = supported
        install_fused_conv(Qwen3_5GatedDeltaNet)
        install_norm_scale(Qwen3_5GatedDeltaNet)
        original = Qwen3_5GatedDeltaNet._causal_conv1d_decode
        if not getattr(original, "_yunshu_split_prefill", False):

            def conv(layer, inputs):
                if split_enabled() and in_prefill_math():
                    return layer.conv1d(inputs)
                return original(layer, inputs)

            conv._yunshu_split_prefill = True  # type: ignore[attr-defined]
            Qwen3_5GatedDeltaNet._causal_conv1d_decode = conv
        return "split64-v1"

    def ane_ffn_targets(self) -> tuple[type, ...]:
        """The dense Qwen3.5 MLP class the Neural Engine FFN split patches (mlx-vlm without it: none)."""
        # Patches upstream mlx-vlm 0.7.8 mlx_vlm.models.qwen3_5.language.Qwen3_5MLP.__call__ (vendor.json kind=patches)
        try:
            from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP
        except ImportError:
            return ()
        return (Qwen3_5MLP,)
