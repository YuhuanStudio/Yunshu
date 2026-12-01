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
        # The four-kernel MoE block (arch/inkling2/moe.py) is built and tested but not installed: with it, kld_ref_decode on this model
        # fails its top-1 allowance (0.9854 against 0.9880 - 0.001) together with the residual kernel, while each of the two alone passes
        # (verify runs inkling2-fullstack / inkling2-varB / inkling2-varC). Install it again once its fp32 route sum or the expert dot order
        # matches gather_qmm closely enough to pass with the residual kernel on.
