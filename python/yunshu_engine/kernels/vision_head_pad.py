# Patches upstream: Blaizzy/mlx-vlm (MIT) mlx_vlm/models/base.py ensure_fused_sdpa
"""Vision attention of head_dim 72 is padded to 96 here, before MLX's fused attention.

mlx-vlm's ``ensure_fused_sdpa`` pads 72 to 80, many towers call ``mx.fast`` themselves, and MLX pads 72 / 80 on to 96
for its NAX kernel (``MLX_SDPA_PAD_HEAD_DIM``). In the server process that padding inside MLX made each call about
twice as slow as a call that arrives already 96 wide (B-590: a 7.7 MP picture, 30,000 patches: 293-324 ms against
116 ms a block; a lone script shows no such difference, and no environment setting, stream or cache limit
reproduces it).

The added columns are zero and the caller's scale (from the true head_dim) is kept, so every score is the same sum;
and from 512 rows on the kernel is the one MLX's own padding reaches. Shorter sequences (a window of a windowed tower)
keep upstream's call.

Upstream: Blaizzy/mlx-vlm (MIT), ``mlx_vlm.models.base.ensure_fused_sdpa``, registered in ``vendor.json`` (patches).
"""

from __future__ import annotations

import sys
from typing import Any

import mlx.core as mx

from . import install_registry
from .patching import PatchSet

PAD_TO = 96
# 72 only: no checkpoint with a head of 80 is here to compare its features against fp32, so that width stays MLX's
_PADDED_WIDTHS = (72,)
# MLX's own rule (``pad_default`` of sdpa_full_self_attention_metal: qL, kL >= 512): from here it pads to 96 itself,
# so padding before the call changes no result, only where it is done
MIN_ROWS = 512

_PATCHES = PatchSet()


def _wide(q: Any, k: Any, v: Any) -> int:
    """The head width to pad from, or 0: this call stays as it is."""
    width = q.shape[-1]
    if (
        width not in _PADDED_WIDTHS
        or v.shape[-1] != width
        or q.dtype not in (mx.float16, mx.bfloat16)
        or q.shape[2] < MIN_ROWS
        or k.shape[2] < MIN_ROWS
    ):
        return 0
    return int(width)


def _pad(width: int, *arrays: Any) -> list:
    return [mx.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, PAD_TO - width)]) for a in arrays]


def _padded(upstream: Any) -> Any:
    """``ensure_fused_sdpa`` with the padding done to 96."""

    def ensure_fused_sdpa(q, k, v, scale, mask=None):
        if not (width := _wide(q, k, v)):
            return upstream(q, k, v, scale, mask=mask)
        out = mx.fast.scaled_dot_product_attention(
            *_pad(width, q, k, v), scale=scale, mask=mask
        )
        return out[..., :width]

    return ensure_fused_sdpa


def _padded_fast(upstream: Any) -> Any:
    """``mx.fast.scaled_dot_product_attention`` with the same padding."""

    def scaled_dot_product_attention(q, k, v, **kwargs):
        if not (width := _wide(q, k, v)):
            return upstream(q, k, v, **kwargs)
        return upstream(*_pad(width, q, k, v), **kwargs)[..., :width]

    return scaled_dot_product_attention


def _padded_base(upstream: Any) -> Any:
    """mlx-vlm's ``base.scaled_dot_product_attention``: a tower passes no K/V cache and no sinks."""

    def scaled_dot_product_attention(
        queries, keys, values, cache, scale, mask, sinks=None
    ):
        if cache is None and sinks is None and (width := _wide(queries, keys, values)):
            out = mx.fast.scaled_dot_product_attention(
                *_pad(width, queries, keys, values), scale=scale, mask=mask
            )
            return out[..., :width]
        return upstream(queries, keys, values, cache, scale, mask, sinks)

    return scaled_dot_product_attention


def _padded_chunks(upstream: Any) -> Any:
    """``base.chunked_attention``: the rows that decide are all of the sequence, not a chunk's."""

    def chunked_attention(queries, keys, values, *args, **kwargs):
        if not (width := _wide(queries, keys, values)):
            return upstream(queries, keys, values, *args, **kwargs)
        return upstream(*_pad(width, queries, keys, values), *args, **kwargs)[
            ..., :width
        ]

    return chunked_attention


# the helpers of ``mlx_vlm.models.base`` that call the fused attention for a tower
_HELPERS = {
    "ensure_fused_sdpa": _padded,
    "scaled_dot_product_attention": _padded_base,
    "chunked_attention": _padded_chunks,
}


class _Fast:
    """``mx.fast`` with the padded attention."""

    def __init__(self) -> None:
        self.scaled_dot_product_attention = _padded_fast(
            mx.fast.scaled_dot_product_attention
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(mx.fast, name)


class _Mx:
    """``mlx.core`` as a tower's module sees it: the same, but for the fused attention."""

    def __init__(self) -> None:
        self.fast = _Fast()

    def __getattr__(self, name: str) -> Any:
        return getattr(mx, name)


def _in_a_tower(name: str) -> bool:
    """A path of ``named_modules`` below a vision tower: a segment that names one (``vision_tower``, ``visual``,
    ``vision_model``). Language, speech and drafter modules are none."""
    return any(
        part.startswith("vision") or part == "visual" for part in name.split(".")
    )


def install(model: Any) -> list[str]:
    """Rebind the attention in the modules that define ``model``'s vision towers; return the modules rebound.

    Every mlx-vlm module that defines a layer of a vision tower of ``model``: the attention helpers it took
    from ``mlx_vlm.models.base``, and its ``mx`` when it calls ``mx.fast`` itself (Qwen2-VL, Qwen2.5-VL, Granite and
    many others do). No list of families: a tower mlx-vlm gains is covered by the same walk
    (``tests/unit/test_vision_head_pad.py`` holds every tower file to these forms). Only where MLX has a NAX kernel to reach. Calling again rebinds nothing twice.
    """
    from .gpu_probe import caps

    if not caps().nax:
        return []
    config = getattr(getattr(model, "config", None), "vision_config", None)
    width = getattr(config, "head_dim", None)
    hidden = getattr(config, "hidden_size", None)
    heads = getattr(config, "num_heads", None) or getattr(
        config, "num_attention_heads", None
    )
    if width is None and isinstance(hidden, int) and isinstance(heads, int) and heads:
        width = hidden // heads
    if isinstance(width, int) and width not in _PADDED_WIDTHS:
        return []  # nothing of this tower is ever padded (an unknown width rebinds: the call decides)
    names = {
        type(module).__module__
        for name, module in model.named_modules()
        if _in_a_tower(name)
    }
    base = sys.modules.get("mlx_vlm.models.base")
    helpers = {h: getattr(base, h, None) for h in _HELPERS}
    done = []
    for name in sorted(names):
        module = sys.modules.get(name)
        if module is None or module is base or not name.startswith("mlx_vlm.models."):
            continue
        rebound = False
        for helper, upstream in helpers.items():
            if upstream is not None and getattr(module, helper, None) is upstream:
                _PATCHES.setattr(module, helper, _HELPERS[helper](upstream))
                rebound = True
        if getattr(module, "mx", None) is mx:
            _PATCHES.setattr(module, "mx", _Mx())
            rebound = True
        if rebound:
            done.append(name)
    return done


def uninstall() -> None:
    _PATCHES.restore()


install_registry.register("kernels.vision_head_pad", uninstall, patches=_PATCHES)
