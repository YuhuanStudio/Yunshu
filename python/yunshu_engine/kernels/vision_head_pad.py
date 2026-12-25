# Patches upstream: Blaizzy/mlx-vlm (MIT) mlx_vlm/models/base.py ensure_fused_sdpa
"""Vision attention of head_dim 72 / 80 is padded to 96 here, before MLX's fused attention.

mlx-vlm's ``ensure_fused_sdpa`` pads 72 to 80 and MLX pads 80 on to 96 for its NAX kernel
(``MLX_SDPA_PAD_HEAD_DIM``). In the server process that second padding made each call about twice as slow as a
call that arrives already 96 wide (B-590: a 7.7 MP picture, 30,000 patches: 293-324 ms against 116 ms a block;
a lone script shows no such difference, and no environment setting, stream or cache limit reproduces it).

The added columns are zero and the caller's scale (from the true head_dim) is kept, so every score is the same sum;
only the kernel that adds it up is another one. Short sequences (a window of a windowed tower) keep upstream's call:
MLX does not pad them either.

Upstream: Blaizzy/mlx-vlm (MIT), ``mlx_vlm.models.base.ensure_fused_sdpa``, registered in ``vendor.json`` (patches).
"""

from __future__ import annotations

import sys
from typing import Any

import mlx.core as mx

from . import install_registry
from .patching import PatchSet

PAD_TO = 96
_PADDED_WIDTHS = (72, 80)
# below this MLX's own call does not pad either (``pad_default`` of sdpa_full_self_attention_metal)
MIN_ROWS = 512

_PATCHES = PatchSet()


def _padded(upstream: Any) -> Any:
    def ensure_fused_sdpa(q, k, v, scale, mask=None):
        width = q.shape[-1]
        if (
            width not in _PADDED_WIDTHS
            or v.shape[-1] != width
            or q.dtype not in (mx.float16, mx.bfloat16)
            or q.shape[2] < MIN_ROWS
            or k.shape[2] < MIN_ROWS
        ):
            return upstream(q, k, v, scale, mask=mask)
        wide = [(0, 0)] * (q.ndim - 1) + [(0, PAD_TO - width)]
        out = mx.fast.scaled_dot_product_attention(
            mx.pad(q, wide),
            mx.pad(k, wide),
            mx.pad(v, wide),
            scale=scale,
            mask=mask,
        )
        return out[..., :width]

    return ensure_fused_sdpa


def install() -> list[str]:
    """Rebind the helper in every loaded mlx-vlm vision module; return the modules rebound.

    Only where MLX has a NAX kernel to reach (without it the wider head is only more arithmetic). Call after the
    model is built (its vision module is imported then). Calling again rebinds only modules loaded since.
    """
    from .gpu_probe import caps

    if not caps().nax:
        return []
    base = sys.modules.get("mlx_vlm.models.base")
    if base is None:
        return []
    upstream = base.ensure_fused_sdpa
    done = []
    for name, module in list(sys.modules.items()):
        if not (name.startswith("mlx_vlm.models.") and name.endswith(".vision")):
            continue
        if getattr(module, "ensure_fused_sdpa", None) is upstream:
            _PATCHES.setattr(module, "ensure_fused_sdpa", _padded(upstream))
            done.append(name)
    return done


def uninstall() -> None:
    _PATCHES.restore()


install_registry.register("kernels.vision_head_pad", uninstall, patches=_PATCHES)
