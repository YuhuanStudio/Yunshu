"""Install hooks of the Inkling 2 family: own the attention modules after the weights are loaded."""

from __future__ import annotations

import logging

from ..generic.hooks import GenericHooks

logger = logging.getLogger(__name__)


class Inkling2Hooks(GenericHooks):
    _config: dict | None = None

    def before_load(self, config) -> None:
        """A community build (model-native tensor names, per-module affine quantization): translate its quantization table to the
        model class's module paths before the model is quantized."""
        self._config = config
        quantization = config.get("quantization")
        if isinstance(quantization, dict) and "model.embed" in quantization:
            from . import community

            config["quantization"] = community.quantization_table(quantization)
            logger.info("inkling2: community layout, quantization table remapped")

    def prepare_weights(self, model, weights, prepare):
        from . import community

        if community.is_community(weights):
            weights = community.remap(weights, self._config or {})
            logger.info(
                "inkling2: community tensor names remapped (%d tensors)", len(weights)
            )
        return super().prepare_weights(model, weights, prepare)

    def fingerprint_extra(self) -> dict:
        """Decode from quantized attention copies changes the K/V a reply appends, so a checkpoint written with it on
        is not one of the lossless model's (only when on: the namespaces of other sessions stay valid)."""
        from yunshu_engine import settings

        bits = settings.get("YUNSHU_DECODE_ATTN_QUANT")
        extra = super().fingerprint_extra()
        return extra if bits == "off" else {**extra, "decode_attn_quant": int(bits)}

    def after_load(self, model) -> None:
        from . import attention, residual

        n = attention.install(model)
        if n:
            logger.info(
                "inkling2: %d attention modules own their banded mask + sink", n
            )
        n = residual.install(model)
        if n:
            logger.info("inkling2: %d attention residuals run as one kernel", n)
        from yunshu_engine import settings

        bits = settings.get("YUNSHU_DECODE_ATTN_QUANT")
        if bits != "off":
            n = attention.set_decode_quant(model, int(bits))
            logger.info(
                "inkling2: %d attention modules decode from %s-bit side copies (YUNSHU_DECODE_ATTN_QUANT, lossy)",
                n,
                bits,
            )
        # The fused sparse MoE block (arch/inkling2/moe.py): the stock router, then the gate + up + softcapped SwiGLU kernel and the
        # down + weighted-sum kernel. Bit-equal to the stock SparseMoE at one decode row (tests/unit/test_inkling2_moe_bit_equal.py:
        # the dots are gather_qmm's, the sigmoid / tanh / divide are MLX's own expressions, the route sum is the stock order with each
        # product rounded first), so it needs no accuracy allowance.
        from . import moe

        n = moe.install(model)
        if n:
            logger.info(
                "inkling2: %d sparse MoE blocks run the fused decode kernels", n
            )
