"""Executable block registry (MODM M-6 / DESIGN section 1): the class that runs one plan choice.

A ``LayerPlan`` names a block by ``(block, kind)`` (``("attention", "qk_norm_gqa")``). The class that implements it
lives in its own ``blocks/`` module, satisfies ``blocks.protocol`` and registers itself with ``@register``; nothing
imports a family. ``get`` imports the module listed in ``MODULES`` on first use, so a block module no one asked for is
never loaded and two block modules never edit the same file.

Calling convention of an attention block on the decode forward (``round_driver/dense.py``): ``bind(module, cfg,
index)`` once at load; then per step ``block(x, spans, lane, cache)`` where ``x`` is ``[B*T, D]`` (the pre-normed
hidden), ``spans`` the step's ``KVPlan`` (slots, offsets, T), ``lane`` the row-exact linear callable
``lane(linear_module, x2d)``, ``cache`` the ragged ``Slots`` (the block writes its keys there). It returns the
attention output after the output projection, ``[B*T, D]``.
"""

from __future__ import annotations

import importlib
from typing import Any

from .protocol import conforms

# (block, kind) -> the module that registers it. A module that does not exist yet is simply not importable: ``get``
# returns None and the plan marks the choice unsupported with that reason.
MODULES: dict[tuple[str, str], str] = {
    ("attention", "plain_gqa"): "yunshu_engine.blocks.attn_plain",
    ("attention", "gated_delta"): "yunshu_engine.blocks.gdn_window",
    ("attention", "qk_norm_gqa"): "yunshu_engine.blocks.attn_qk_norm",
    ("attention", "sliding_window_attention"): "yunshu_engine.blocks.attn_window",
    ("attention", "mla_attention"): "yunshu_engine.blocks.attn_mla",
    ("mlp", "swiglu_dense"): "yunshu_engine.blocks.mlp",
    ("mlp", "geglu_dense"): "yunshu_engine.blocks.mlp",
    ("mlp", "routed_moe"): "yunshu_engine.blocks.mlp_routed",
    ("kv", "compressed"): "yunshu_engine.blocks.kv_compressed",
    ("kv", "mla_latent_indexed"): "yunshu_engine.blocks.kv_indexed",
}

_BLOCKS: dict[tuple[str, str], type] = {}


def register(block: str, cls: type) -> type:
    """Class decorator: register ``cls`` under ``(block, cls.kind)`` after checking it satisfies the protocol."""
    problems = conforms(cls)
    if problems:
        raise TypeError(
            f"{cls.__name__} does not satisfy the block protocol: {problems}"
        )
    _BLOCKS[(block, cls.kind)] = cls  # type: ignore[attr-defined]
    return cls


def get(block: str, kind: str) -> type | None:
    """The registered class for ``(block, kind)``, importing its module on first use; None when there is none."""
    key = (block, kind)
    if key not in _BLOCKS and key in MODULES:
        try:
            importlib.import_module(MODULES[key])
        except ModuleNotFoundError as exc:
            if exc.name != MODULES[key]:
                raise
    return _BLOCKS.get(key)


def registered() -> dict[tuple[str, str], type]:
    return dict(_BLOCKS)


class BindRefusedError(ValueError):
    """A block's bind-time self-check found it not bit-equal to the module it would replace."""


def _own_input(module: Any) -> Any:
    """A fixed tiny random input of the module's width and dtype: the first projection's input features."""
    import mlx.core as mx

    proj = module.gate_proj
    if hasattr(proj, "scales"):
        width, dtype = int(proj.scales.shape[-1]) * int(proj.group_size), proj.scales.dtype
    else:
        width, dtype = int(proj.weight.shape[-1]), proj.weight.dtype
    return mx.random.normal((1, 2, width), key=mx.random.key(0)).astype(dtype)


def _self_check(block: str, made: Any, module: Any) -> None:
    """Refuse a dense MLP block whose ``native`` forward differs from the module's own on a tiny fixed input. A wrong
    activation probe (SiLU run for a GELU module) is caught here whatever caused it."""
    if block != "mlp" or not hasattr(made, "native") or not hasattr(module, "gate_proj"):
        return
    import mlx.core as mx

    x = _own_input(module)
    got, want = made.native(x), module(x)
    mx.eval(got, want)
    if got.shape != want.shape or not bool(mx.array_equal(got, want)):
        from yunshu_engine import fallbacks

        reason = f"{type(made).__name__} is not bit-equal to {type(module).__name__} on a probe input"
        fallbacks.record("plan_bind_refused", f"{block}:{made.kind}: {reason}")
        raise BindRefusedError(reason)


def bind(block: str, kind: str, module: Any, cfg: Any, index: int = 0) -> Any:
    cls = get(block, kind)
    if cls is None:
        raise KeyError(f"no executable {block} block for kind {kind!r}")
    made = cls.bind(module, cfg, index)  # type: ignore[attr-defined]
    _self_check(block, made, module)
    return made
