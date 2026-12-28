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
from typing import Any, cast

from .protocol import conforms

# (block, kind) -> the module that registers it. A module that does not exist yet is simply not importable: ``get``
# returns None and the plan marks the choice unsupported with that reason.
MODULES: dict[tuple[str, str], str] = {
    ("attention", "plain_gqa"): "yunshu_engine.blocks.attn_plain",
    ("attention", "gated_delta"): "yunshu_engine.blocks.gdn_window",
    ("attention", "qk_norm_gqa"): "yunshu_engine.blocks.attn_qk_norm",
    ("attention", "staged_gqa"): "yunshu_engine.blocks.attn_stages",
    ("attention", "kv_shared_attention"): "yunshu_engine.blocks.attn_stages",
    ("attention", "sliding_window_attention"): "yunshu_engine.blocks.attn_window",
    ("attention", "mla_attention"): "yunshu_engine.blocks.attn_mla",
    ("mlp", "swiglu_dense"): "yunshu_engine.blocks.mlp",
    ("mlp", "geglu_dense"): "yunshu_engine.blocks.mlp",
    ("mlp", "plain_mlp"): "yunshu_engine.blocks.mlp",
    ("mlp", "gated_mlp"): "yunshu_engine.blocks.mlp",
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


def _own_input(module: Any, projection: Any = None) -> Any:
    """A fixed tiny random input of the module's width and dtype: the first projection's input features."""
    import mlx.core as mx

    width, dtype = projection_input(
        projection if projection is not None else module.gate_proj
    )
    return mx.random.normal((1, 2, width), key=mx.random.key(0)).astype(dtype)


def projection_input(proj: Any) -> tuple[int, Any]:
    """(input features, floating dtype) of a linear: dense, affine-quantized (scales) or bit-packed (``in_features`` with an integer weight)."""
    import mlx.core as mx

    # a per-request LoRA projection wraps the base layer
    while "weight" not in proj and "scales" not in proj and "base" in proj:
        proj = proj["base"]
    if hasattr(proj, "scales"):
        return int(proj.scales.shape[-1]) * int(proj.group_size), proj.scales.dtype
    weight = proj.weight
    width = int(getattr(proj, "in_features", 0) or weight.shape[-1])
    if mx.issubdtype(weight.dtype, mx.floating):
        return width, weight.dtype
    scale = getattr(proj, "weight_scale", None)
    return width, scale.dtype if scale is not None and mx.issubdtype(
        scale.dtype, mx.floating
    ) else mx.float32


ATTENTION_CHECK_RTOL = 1e-3
"""The rule: ``max |native - module| <= ATTENTION_CHECK_RTOL * max |module|`` on a fixed 5-token input (no cache, no mask). Not bit-exact on purpose:
a block that reorders a reduction differs by ~1e-6 of the scale in float32 (1e-3 under bf16 rounding); a skipped norm, output gate or scale moves the
output by percent (the Hunyuan-v1 skipped norm was 33%). Tests: tests/unit/test_attention_bind_self_check.py (a skipped gate and a skipped norm fail)."""

# structure signature -> refusal reason (None: passed)
_CHECKED: dict[tuple, str | None] = {}


def reset_self_check_cache() -> None:
    _CHECKED.clear()


def _attention_self_check(made: Any, module: Any) -> None:
    """Refuse an attention block whose ``native`` call differs from the module's own forward on a fixed input (a stage the block does not
    compute: a norm after rope, an output gate, a scale), by the rule in ``ATTENTION_CHECK_RTOL``. A call the module cannot take without model
    state (shared KV, positions) is not checked. Structural: it runs once per distinct (block, module class, children, width, dtype)."""
    import logging
    import time

    import mlx.core as mx

    unhandled = _unhandled_children(made, module)
    if unhandled:
        _refuse(
            made,
            f"{type(module).__name__} has {', '.join(unhandled)}, which {type(made).__name__} does not compute (a parameterless stage included)",
        )
    # nn.Module is a dict: an empty one is falsy, so no `or`
    proj = getattr(module, "q_proj", None)
    if proj is None:
        from .stage_names import FUSED_QKV, first_of

        proj = first_of(module, FUSED_QKV)
    if proj is None or not hasattr(made, "native"):
        return
    base = _unwrapped_projection(proj)
    try:
        width, dtype = projection_input(base)
    # an opaque wrapper: refused with its name, never silently unchecked
    except AttributeError:
        _refuse(
            made,
            f"cannot read the width of {type(proj).__name__} (an opaque wrapper around the q projection): the self-check cannot run",
        )
    try:
        structure = tuple(sorted(module.children()))
    except Exception:  # noqa: BLE001
        structure = ()
    key = (
        type(made).__name__,
        type(module).__name__,
        structure,
        width,
        str(dtype),
        getattr(made, "kind", ""),
    )
    # structural: one probe per distinct layer structure, the verdict is reused for every layer of it
    if key in _CHECKED:
        if _CHECKED[key] is not None:
            _refuse(made, cast(str, _CHECKED[key]))
        return
    t0 = time.perf_counter()
    x = mx.random.normal((1, 5, width), key=mx.random.key(1)).astype(dtype)
    kw = made.probe_kwargs(x) if hasattr(made, "probe_kwargs") else {}

    def _probe(fresh_cache: bool):
        # an attention that reads ``cache.offset`` takes a fresh empty cache: the same fixed input, nothing stored before it
        def cache():
            from mlx_lm.models.cache import KVCache

            return KVCache() if fresh_cache else None

        w = module(x, None, cache(), **kw)
        w = w[0] if isinstance(w, tuple) else w
        mx.eval(w)
        try:
            g = made.native(x, None, cache(), **kw)
            g = g[0] if isinstance(g, tuple) else g
            mx.eval(g)
        except Exception as exc:  # noqa: BLE001 - the stock module just proved this input is valid
            reason = f"{type(made).__name__}.native failed where the module runs ({type(exc).__name__}: {str(exc)[:120]})"
            _CHECKED[key] = reason
            _refuse(made, reason)
        return g, w

    try:
        try:
            got, want = _probe(False)
        except AttributeError as exc:
            if "offset" not in str(exc):
                raise
            # Qwen3-Omni's Thinker attention (mlx-vlm) reads cache.offset: a bare call needs an empty cache, not None
            got, want = _probe(True)
    except BindRefusedError:
        raise
    except Exception as exc:  # noqa: BLE001 - the module cannot take this bare call (it needs model state: shared KV, positions)
        _CHECKED[key] = None
        _skipped(
            made,
            f"{type(module).__name__} cannot be called bare ({type(exc).__name__}: {str(exc)[:80]})",
        )
        return
    scale = float(cast(float, mx.max(mx.abs(want.astype(mx.float32))).item())) or 1.0
    worst = float(
        cast(
            float,
            mx.max(mx.abs(got.astype(mx.float32) - want.astype(mx.float32))).item(),
        )
    )
    logging.getLogger(__name__).info(
        "attention bind self-check %s on %s: %.1f ms, relative difference %.2e",
        made.kind, type(module).__name__, (time.perf_counter() - t0) * 1e3, worst / scale,
    )  # fmt: skip
    if got.shape != want.shape or worst > ATTENTION_CHECK_RTOL * scale:
        reason = (
            f"{type(made).__name__}.native differs from {type(module).__name__} by {worst / scale:.2e} of the output scale "
            f"(limit {ATTENTION_CHECK_RTOL:.0e}) on a probe input"
        )
        _CHECKED[key] = reason
        _refuse(made, reason)
    _CHECKED[key] = None


_PROJECTION_CHILDREN = frozenset(
    (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "qkv_proj",
        "q_k_v_proj",
        "c_attn",
        "dense",
        "out_proj",
        "c_proj",
        "rope",
        "rotary_emb",
        "indexer",
    )
)


def _unhandled_children(made: Any, module: Any) -> list[str]:
    """For a block that declares ``computes`` (the module children it applies besides the projections and rope): the module's sub-modules it does
    not. Structural, so a parameterless stage (a scale-free value norm) is seen, and a block without a ``native`` call is covered too."""
    computes = getattr(made, "computes", None)
    items = getattr(module, "items", None)
    if computes is None or not callable(items):
        return []
    return sorted(
        k
        for k, v in items()
        if k not in _PROJECTION_CHILDREN
        and k not in computes
        and callable(getattr(v, "parameters", None))
    )


def _unwrapped_projection(proj: Any) -> Any:
    """The linear under a wrapper that adds a per-row delta on top of it (the per-row LoRA linear keeps its ``base``): the block computes the base
    path, and the probe runs with no adapter selected, so the check reads and runs the base."""
    seen = 0
    while (
        seen < 4
        and not hasattr(proj, "scales")
        and getattr(proj, "weight", None) is None
    ):
        inner = proj.get("base") if hasattr(proj, "get") else None
        if inner is None:
            inner = getattr(proj, "base", None)
        if inner is None:
            break
        proj, seen = inner, seen + 1
    return proj


def _skipped(made: Any, reason: str) -> None:
    """Count a check that could not run (fallbacks + engagement; the census shows it)."""
    from yunshu_engine import engagement, fallbacks

    fallbacks.record("plan_bind_check_skipped", f"attention:{made.kind}: {reason}")
    engagement.count(f"bind_check_skipped_attention_{made.kind}")


def _refuse(made: Any, reason: str) -> None:
    """Count the refusal (fallbacks + engagement: /v1/yunshu/status and the census show it) and refuse."""
    from yunshu_engine import engagement, fallbacks

    fallbacks.record("plan_bind_refused", f"attention:{made.kind}: {reason}")
    engagement.count(f"bind_refused_attention_{made.kind}")
    raise BindRefusedError(reason)


def _self_check(block: str, made: Any, module: Any) -> None:
    """Refuse a dense MLP block whose ``native`` forward differs from the module's own on a tiny fixed input. A wrong
    activation probe (SiLU run for a GELU module) is caught here whatever caused it."""
    if block == "attention":
        _attention_self_check(made, module)
        return
    probe_projection = getattr(made, "probe_projection", None)
    if (
        block != "mlp"
        or not hasattr(made, "native")
        or not (hasattr(module, "gate_proj") or probe_projection is not None)
    ):
        return
    import mlx.core as mx

    x = _own_input(module, probe_projection)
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
