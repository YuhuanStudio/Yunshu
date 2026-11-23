"""MLP blocks of the round driver (M4): one interface per structure, chosen per layer by structure.

``RoutedMoE`` for a layer with routed experts (a ``switch_mlp``: router, experts and a shared expert),
``DenseMLP`` for a gated SwiGLU (``gate_proj`` / ``up_proj`` / ``down_proj``). ``block_for`` picks one from the
module's attributes; nothing here names a model family. The bodies are the calls the layers made before M4:
``packed`` is the prefill / verify segment form (``forward._mlp``), ``verified`` the verifier's own
``_feed_forward`` (kept a method call, so the kernels that patch it still apply), and ``fused`` the Flash-Next
fused router + experts (``tf_hc_forward._moe``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, Self

import mlx.core as mx

from .protocol import Invariance
from .registry import register


def _cat(parts: list) -> mx.array:
    """Token-axis concatenation; one part is returned as is (a copy of every
    projection output of a 4096-row step costs ~0.2 s per 8K prompt)."""
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)


def _project(
    lin, x: mx.array, spans: list[tuple[int, int]], lane: list[bool]
) -> mx.array:
    """``lin`` over the packed tokens, one matmul per segment: a segment's
    result is what it would be as the only segment of a step. Lane projections
    run MLX's quantized matmul on a transient stock-layout weight
    (``LaneLinear.prefill``); anything else is called per segment."""
    parts = [x[:, s:e] for s, e in spans]
    if not hasattr(lin, "prefill"):
        return _cat([lin(p) for p in parts])
    outs: list = [None] * len(parts)
    stock = [i for i, short in enumerate(lane) if not short]
    if stock:
        for i, o in zip(stock, lin.prefill([parts[i] for i in stock]), strict=True):
            outs[i] = o
    for i, short in enumerate(lane):
        if short:
            outs[i] = lin(parts[i])
    return _cat(outs)


_PROVIDERS: dict[str, Callable[..., Any]] = {}


def register_fused_moe(fn: Callable[[Any, mx.array], Any]) -> None:
    """The family's fused router + experts ``fn(mlp, x2d)``; the arch's install hook registers it."""
    _PROVIDERS["fused_moe"] = fn


def get_fused_moe() -> Callable[[Any, mx.array], Any]:
    """The registered fused router + experts. Raises when none is registered (no silent fallback)."""
    try:
        return _PROVIDERS["fused_moe"]
    except KeyError:
        raise RuntimeError(
            "no fused_moe provider registered: the family's install_kernels must run first"
        ) from None


def register_swiglu(fn: Callable[[mx.array, mx.array], mx.array]) -> None:
    """The family's SwiGLU ``fn(gate, up)`` the packed dense MLP calls; the shared install hook registers it."""
    _PROVIDERS["swiglu"] = fn


def get_swiglu() -> Callable[[mx.array, mx.array], mx.array]:
    """The registered SwiGLU. Raises when none is registered (no silent fallback)."""
    try:
        return _PROVIDERS["swiglu"]
    except KeyError:
        raise RuntimeError(
            "no swiglu provider registered: the family's install_kernels must run first"
        ) from None


def routed(mlp: Any) -> bool:
    """True for a module with routed experts (the structure ``forward._mlp`` always split on)."""
    return hasattr(mlp, "switch_mlp")


def block_for(mlp: Any) -> DenseMLP | RoutedMoE:
    """The block of one layer's MLP module."""
    return RoutedMoE(mlp) if routed(mlp) else DenseMLP(mlp)


def _swiglu() -> Any:
    try:
        from mlx_lm.models.activations import swiglu

        return swiglu
    except ImportError:  # pragma: no cover - older mlx-lm
        import mlx.nn as nn

        return lambda gate, up: nn.silu(gate) * up


class DenseMLP:
    """Gated SwiGLU over ``gate_proj`` / ``up_proj`` / ``down_proj``."""

    kind: ClassVar[str] = "swiglu_dense"
    invariance: ClassVar[Invariance] = Invariance(False)

    def __init__(self, mlp: Any, index: int = 0) -> None:
        self.mlp = mlp
        self.index = int(index)

    @classmethod
    def bind(cls, module: Any, cfg: Any = None, index: int = 0) -> Self:
        return cls(module, index)

    def __call__(self, x2d: mx.array, spans: Any, lane: Any) -> mx.array:
        return self.packed(x2d, spans, lane)

    def native(self, x: mx.array) -> mx.array:
        """The model's own ``mlp(x)``: ``down_proj(swiglu(gate_proj(x), up_proj(x)))`` through the module's own
        projections and mlx-lm's SwiGLU (never the registered provider), so it is bit-equal to the module."""
        mlp = self.mlp
        out: mx.array = mlp.down_proj(_swiglu()(mlp.gate_proj(x), mlp.up_proj(x)))
        return out

    def packed(self, x: mx.array, spans: list, lane: list) -> mx.array:
        """The packed segment form: each projection per segment (lane projections as their own kernel)."""
        swiglu = get_swiglu()
        mlp = self.mlp
        h = swiglu(
            _project(mlp.gate_proj, x, spans, lane),
            _project(mlp.up_proj, x, spans, lane),
        )
        return _project(mlp.down_proj, h, spans, lane)

    def rows(self, x: mx.array, linear: Any) -> mx.array:
        """The decode-batch form: ``x`` [rows, D] through gate / up / SwiGLU / down with ``linear`` (row-exact)."""
        swiglu = _swiglu()
        mlp = self.mlp
        out: mx.array = linear(
            mlp.down_proj, swiglu(linear(mlp.gate_proj, x), linear(mlp.up_proj, x))
        )
        return out

    def verified(self, verifier: Any, x: mx.array) -> mx.array:
        """The verifier's own feed-forward (a method call: the verify kernels patch it)."""
        out: mx.array = verifier._feed_forward(self.mlp, x)
        return out

    def fused(self, x2d: mx.array) -> Any:
        """The fused router + experts attempt. A dense layer has none: the call still runs (its plan check
        records the ``tf_moe_plan`` fallback, as it always did) and returns None."""
        return _fused(self.mlp, x2d)


def _geglu_of(mlp: Any) -> Callable[[mx.array, mx.array], mx.array]:
    """The module's own GeGLU: the ``geglu`` function of the module's python module when it has one (Gemma-4: a compiled
    ``gelu_approx(gate) * up``), else the plain ``gelu_approx(gate) * up`` (Gemma-3 text). The block never re-derives the
    activation, so its bits are the module's."""
    import sys

    own = getattr(sys.modules.get(type(mlp).__module__), "geglu", None)
    if callable(own):
        return own  # type: ignore[no-any-return]
    import mlx.nn as nn

    return lambda gate, up: nn.gelu_approx(gate) * up


class GegluDense:
    """Gated GeGLU over ``gate_proj`` / ``up_proj`` / ``down_proj`` (a non-SiLU gate activation: ``swiglu_dense`` would run
    SiLU and change the output). The activation is the module's own (``_geglu_of``)."""

    kind: ClassVar[str] = "geglu_dense"
    invariance: ClassVar[Invariance] = Invariance(False)

    def __init__(self, mlp: Any, index: int = 0) -> None:
        self.mlp = mlp
        self.index = int(index)
        self._act = _geglu_of(mlp)

    @classmethod
    def bind(cls, module: Any, cfg: Any = None, index: int = 0) -> Self:
        return cls(module, index)

    def __call__(self, x2d: mx.array, spans: Any, lane: Any) -> mx.array:
        return self.packed(x2d, spans, lane)

    def native(self, x: mx.array) -> mx.array:
        """The model's own ``mlp(x)``: ``down_proj(geglu(gate_proj(x), up_proj(x)))`` through its own projections."""
        mlp = self.mlp
        out: mx.array = mlp.down_proj(self._act(mlp.gate_proj(x), mlp.up_proj(x)))
        return out

    def packed(self, x: mx.array, spans: list, lane: list) -> mx.array:
        mlp = self.mlp
        h = self._act(
            _project(mlp.gate_proj, x, spans, lane),
            _project(mlp.up_proj, x, spans, lane),
        )
        return _project(mlp.down_proj, h, spans, lane)

    def rows(self, x: mx.array, linear: Any) -> mx.array:
        mlp = self.mlp
        out: mx.array = linear(
            mlp.down_proj, self._act(linear(mlp.gate_proj, x), linear(mlp.up_proj, x))
        )
        return out

    def verified(self, verifier: Any, x: mx.array) -> mx.array:
        out: mx.array = verifier._feed_forward(self.mlp, x)
        return out

    def fused(self, x2d: mx.array) -> Any:
        return None


class RoutedMoE:
    """Router, routed experts and shared expert of a sparse MoE block."""

    def __init__(self, mlp: Any) -> None:
        self.mlp = mlp

    @property
    def streamed(self) -> bool:
        """The experts are served from a slot arena (``expert_stream``): the router's picks are only known on
        the host, so the fused router + experts kernels (which route inside the kernel) cannot run."""
        from ..expert_stream import StreamedSwitch

        return isinstance(self.mlp.switch_mlp, StreamedSwitch)

    def packed(self, x: mx.array, spans: list, lane: list) -> mx.array:
        """One call per segment: an expert matmul groups the tokens it is given, so packing segments would
        make a row depend on its neighbours. A single segment is the flat call."""
        return _cat([self.mlp(x[:, s:e]) for s, e in spans])

    def verified(self, verifier: Any, x: mx.array) -> mx.array:
        out: mx.array = verifier._feed_forward(self.mlp, x)
        return out

    def fused(self, x2d: mx.array) -> Any:
        """The fused router + experts (<= MAX_ROWS rows): ``("grouped", ...)`` or None (the caller falls back
        to ``verified``). Streamed experts: the same kernels, reading the arena slots of the call's picks."""
        return _fused(self.mlp, x2d)


def _fused(mlp: Any, x2d: mx.array) -> Any:
    return get_fused_moe()(mlp, x2d)


register("mlp", DenseMLP)
register("mlp", GegluDense)
