# Upstream (patches): Blaizzy/mlx-vlm (MIT) mlx_vlm.models.deepseek_v4.hyper_connection.HyperConnection.apply_branch (see vendor.json)
"""Row-invariant hyper-connection sublayers for short decode windows (DeepSeek-V4, GLM-5.3).

Upstream's ``apply_branch`` takes fused kernels for a window of 2..8 positions (collapse + norm in one
launch, and the MoE's hc-expand folded into its down projection); their rounding differs from the one-token
decode path (probe 11-16, DeepSeek-V4-Flash: 0 of 516 windows bitwise equal, max abs 0.25 / 0.5, while the
attention block, the routed + shared experts and the router are bitwise equal at every window length).
Here a window runs the decode path's own per-position calls for the hyper-connection arithmetic (collapse,
norm, expand) and one batched call for the branch, so the experts of the window are still read once.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from yunshu_engine.kernels import install_registry

from .patching import PatchSet

_PATCHES = PatchSet()
_DONE: dict = {"installed": False}


def install() -> bool:
    """Patch ``HyperConnection.apply_branch`` once; False when the model package has no such class."""
    if _DONE["installed"]:
        return True
    try:
        from mlx_vlm.models.deepseek_v4 import hyper_connection as hc
    except ImportError:
        return False
    cls = hc.HyperConnection
    stock = cls.apply_branch

    def apply_branch(
        self: Any, x: mx.array, norm: Any, branch: Any, *args: Any, **kwargs: Any
    ):
        length = x.shape[1]
        if x.ndim != 4 or not 1 < length <= hc.DECODE_BLOCK_SIZE or self.training:
            return stock(self, x, norm, branch, *args, **kwargs)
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

    _PATCHES.setattr(cls, "apply_branch", apply_branch)
    _DONE["installed"] = True
    return True


def uninstall() -> None:
    """Put back ``HyperConnection.apply_branch``."""
    _PATCHES.restore()
    _DONE["installed"] = False


install_registry.register("kernels.hc_rows", uninstall, patches=_PATCHES)
