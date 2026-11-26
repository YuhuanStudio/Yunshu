# Upstream (patches): Blaizzy/mlx-vlm (MIT) mlx_vlm.models.deepseek_v4.hyper_connection.HyperConnection.apply_branch (see vendor.json)
"""Row-invariant hyper-connection sublayers for short decode windows (DeepSeek-V4, GLM-5.3).

Upstream's ``apply_branch`` takes fused kernels for a window of 2..8 positions (collapse + norm in one
launch, and the MoE's hc-expand folded into its down projection); their rounding differs from the one-token
decode path (probe 11-16, DeepSeek-V4-Flash: 0 of 516 windows bitwise equal, max abs 0.25 / 0.5, while the
attention block, the routed + shared experts and the router are bitwise equal at every window length).
Here a window runs the decode path's own per-position calls for the hyper-connection arithmetic (collapse,
norm, expand) and one batched call for the branch, so the experts of the window are still read once.

The override lives on a mixin that ``blocks.owned.own`` puts in front of THIS model's ``HyperConnection`` modules (MS-059):
the upstream class is never patched, so another DeepSeek-V4 / GLM-5.3 model in the same process (or the same model
loaded without the round driver) keeps upstream's fused window path.
"""

from __future__ import annotations

import logging
from typing import Any

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.blocks import owned

logger = logging.getLogger(__name__)
_cell = engagement.cheap("hc_rows")  # one count per window sublayer call this model's modules ran position by position


def _upstream() -> Any:
    from mlx_vlm.models.deepseek_v4 import hyper_connection

    return hyper_connection


class RowInvariantHyperConnection:
    """Mixin of an owned ``HyperConnection``: the window ``apply_branch`` of this model only."""

    OWNED_BY = "kernels.hc_rows"  # the patching module whose uninstall releases the modules owned with this mixin

    def apply_branch(
        self: Any, x: mx.array, norm: Any, branch: Any, *args: Any, **kwargs: Any
    ):
        hc = _upstream()
        length = x.shape[1]
        if x.ndim != 4 or not 1 < length <= hc.DECODE_BLOCK_SIZE or self.training:
            return super().apply_branch(x, norm, branch, *args, **kwargs)  # type: ignore[misc]
        if not _cell[0]:
            logger.info("hc_rows engaged: a %d-position window runs the one-token hyper-connection path", length)
        _cell[0] += 1
        parts = [self(mx.contiguous(x[:, i : i + 1])) for i in range(length)]
        collapsed = norm(mx.concatenate([p[0] for p in parts], axis=1))
        post = mx.concatenate([p[1] for p in parts], axis=1)
        comb = mx.concatenate([p[2] for p in parts], axis=1)
        output = branch(collapsed, *args, **kwargs)
        extra: tuple = ()
        if isinstance(output, tuple):
            output, extra = output[0], tuple(output[1:])
        expanded = mx.concatenate(
            [
                hc._hc_expand_op(
                    output[:, i : i + 1],
                    x[:, i : i + 1],
                    post[:, i : i + 1],
                    comb[:, i : i + 1],
                )
                for i in range(length)
            ],
            axis=1,
        )
        return (expanded, *extra) if extra else expanded


def install(language_model: Any) -> int:
    """Own every ``HyperConnection`` module of ``language_model`` with the row-invariant window ``apply_branch``
    (idempotent); the number of modules this call took. 0 when the model has none or mlx-vlm has no DeepSeek-V4.
    ``language_model`` must expose ``named_modules()`` (an ``nn.Module``, or the ``TextLM`` wrapper that delegates to one): an object
    without it raises AttributeError instead of counting as "no hyper-connection modules"."""
    try:
        hc = _upstream()
    except ImportError:
        return 0
    return sum(
        owned.own(module, RowInvariantHyperConnection)
        for _, module in language_model.named_modules()
        if isinstance(module, hc.HyperConnection)
    )


def uninstall() -> int:
    """Put the model's own class back on every module this kernel owns; the number restored. ``install_registry.restore_all``
    reaches the same modules through ``blocks.owned`` (its ``release_all``)."""
    return owned.release(RowInvariantHyperConnection.OWNED_BY)
