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

        from yunshu_engine.kernels.gdn_prefill import install_split_hooks

        install_split_hooks(lm, Qwen3_5GatedDeltaNet)
        return "split64-v1"

    def ane_ffn_targets(self) -> tuple[type, ...]:
        """The dense Qwen3.5 MLP class the Neural Engine FFN split patches (mlx-vlm without it: none)."""
        # Patches upstream mlx-vlm 0.7.8 mlx_vlm.models.qwen3_5.language.Qwen3_5MLP.__call__ (vendor.json kind=patches)
        try:
            from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP
        except ImportError:
            return ()
        return (Qwen3_5MLP,)
